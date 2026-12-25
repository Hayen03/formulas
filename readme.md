# Formulas

A small, sandboxed expression language for tabletop tools, embedded in Rust: dice, arithmetic, lists, dictionaries, strings, functions and comprehensions.

```text
2d6 + strength                          dice notation
[x * 2 for x in range(5) if x % 2]      comprehensions
fn a, b -> a ** 2 + b ** 2              first-class functions
name[0].isupper()                       characters, written c'a'
Level ${level + 1}                      text with substitutions, for Engine::format
```

The full syntax is in [`syntax.pdf`](syntax.pdf). Python bindings live in [`pyformulas/`](pyformulas/) with wheels accessible at [`https://hayen.ca/formulas_wheels/`](https://hayen.ca/formulas_wheels/).

## Usage

An `Engine` evaluates formulas. It owns the random number generator, the global functions and the resource limits; `Engine::new(Some(seed))` makes random results reproducible, and `Engine::new(None)` seeds from the OS. Variables come from an `Env`, which maps names to `Value`s.

```rust
use formulas::{Engine, Env, Value};

fn main() -> formulas::Result<()> {
    let mut engine = Engine::new(Some(42));
    let mut env = Env::new();
    env.insert("price", Value::Int(12))?;
    env.insert("quantity", Value::Int(3))?;

    assert_eq!(engine.evaluate("price * quantity", &env)?, Value::Int(36));

    let text = engine.format("Total: ${price * quantity}".into(), &env)?;
    assert_eq!(&*text, "Total: 36");
    Ok(())
}
```

- `engine.evaluate(source, &env)` parses and evaluates a formula. It parses on every call.
- `engine.evalexpr(&expr, &env)` evaluates a parsed formula. Parse once with `compile_expr(source)`, or with `Tokenizer` and `Parser`, to evaluate the same formula many times.
- `engine.format(text, &env)` expands `${expression}` and `$name` substitutions in text; `$$` is a literal `$`.
- `validate_formula_syntax(source)` checks syntax only; `parse_next(source)` parses the formula at the start of a longer text and returns where it ends.

## Errors

Every fallible function returns `formulas::Result`, with the error type `formulas::Error`. Related variants are grouped: `Error::Limit(LimitError)`, `Error::Lookup(LookupError)`, `Error::Arithmetic(ArithmeticError)`, `Error::Conversion(ConversionError)`, `Error::Obj(ObjError)` and `Error::Registry(RegistryError)`. Functions that fail in one group only return that group's type, which `?` converts into `Error`. Errors gather context as they pass through formulas and calls:

- `error.without_context()` returns the underlying variant, to match on;
- `format!("{error:#}")` shows the full context chain;
- `error.to_dict()` gives the error as a formula dictionary, as `try(f, handler)` passes it to `handler`.

## Custom built-ins

A built-in is a Rust function `fn(&[Value], &mut Engine, &Env) -> Result<Value>`. It receives the evaluated arguments (for a method, the receiver first), the engine, and the caller's environment. `Value::func` wraps one as a named value; put it in an environment and give the engine that environment as its globals. Making `GLOBAL_ENV` its parent keeps the standard built-ins:

```rust
use formulas::{Engine, Env, Result, Value, GLOBAL_ENV};

fn double(args: &[Value], _: &mut Engine, _: &Env) -> Result<Value> {
    args[0].try_mul(&Value::Int(2))
}

let mut globals = Env::new();
let (name, value) = Value::func("double", double);
globals.insert(name, value)?;
let mut engine = Engine::new(None).with_globals(globals.with_parent(&GLOBAL_ENV));
```

A built-in that builds large values calls `engine.charge_alloc(bytes)?` before allocating, or gets its vector from `engine.try_vec(capacity)?`. One that loops many times without evaluating formula code calls `engine.charge_steps(n)?`. Both keep custom built-ins under the resource limits below.

## Namespaces

Engine globals and custom types live in namespaces, and formulas reach them by path: `time::date(2026, 12, 24)`, `geo::Point(1, 2)`. The root namespace holds the built-ins and the bindings given to `with_globals`. `engine.add_global(&["geo"], "origin", value)?` binds a global in a namespace, creating it if needed; a built-in made with `Value::func` takes the namespace it is registered in, and serializes under it.

An `Env` passed to an evaluation can hold namespaced bindings too: `env.with_namespace(&["geo"])?` puts its own bindings in `geo`, read as `geo::origin` only. A path looks in the environment's namespaced bindings first, then in the engine's, item by item. Bindings in the root namespace, `with_namespace(&[])`, are read both as `origin` and `::origin`. `solidified` keeps each namespace apart, as an owned parent.

A free binding, local or from the environment, shadows a namespace of the same name: with `geo` bound, `geo::origin` is an error. A leading `::` starts from the root and skips free bindings: `::geo::origin`, or `::max(a, b)` when `max` is bound.

Directly inside brackets, `::` separates slice bounds, as in `xs[::2]` and `xs[1::2]`. A path there goes in parentheses: `xs[(geo::origin)]`.

The `time` namespace works with ints: an instant is milliseconds since 1970-01-01 00:00 UTC, and a duration is milliseconds too. Every function works in UTC.

| Functions | Purpose |
| --- | --- |
| `date(y, m, d, h, mi, s, ms)`, `from_parts(dict)`, `time(h, mi, s, ms)` | Build an instant, or a time of day. Missing time parts count as 0. |
| `duration(d, h, mi, s, ms)` | Build a duration; the parts are unbounded. |
| `weeks`, `days`, `hours`, `minutes`, `seconds` | The whole units in a duration, rounded toward zero. |
| `year`, `month`, `day`, `hour`, `minute`, `second`, `millisecond`, `weekday`, `yearday` | One part of an instant. `weekday` is 1 for Monday to 7 for Sunday. |
| `date_of`, `time_of`, `to_parts` | The midnight, the time of day, or every part of an instant. |
| `add_months`, `add_years` | Move by calendar months, clamping the day to the end of the month. |
| `days_in_month(y, m)`, `is_leap_year(y)` | Calendar facts. |
| `fmt(t, format)` | Format with `strftime`-like directives: `%Y-%m-%d %H:%M:%S`, `%L` for milliseconds, `%F`, `%T`, `%a`, `%B`, ... |

## Custom types

A Rust type that implements `TypeObj` becomes a formula type once registered: `Engine::new(None).register::<Point>()`, or `engine.add_type::<Point>()?`, which says why a type is refused. Formulas then call `Point(1, 2)` to construct one, read its members (`p.x`), call the methods it registers (`p.norm()`, `Point.origin()`) and apply operators to it. For `a + b` with an object operand, `a`'s type answers first, then `b`'s as the right-hand operand. `obj.cast::<Point>()` gets the Rust value back.

Type names follow identifier rules and cannot be keywords or built-in type names. By convention they start with a capital letter. A binding with the same name shadows the type. `TypeObj::NAMESPACE` puts the type in a namespace: with `&["geo"]`, formulas call `geo::Point(1, 2)`. An object returns its type's path from `type_path`; build it once with `T::build_type_path()` and keep it, in a `LazyLock` for example.

## Resource limits

A formula a few characters long can describe enormous work: `range(10**12)`, `'x' * 10**12`, or a recursive function that branches at every call. Each top-level evaluation is therefore bounded:

| Limit | Set with | Default | Error |
| --- | --- | --- | --- |
| Call depth | `with_max_rec(n)` | 32 | `LimitError::Recursion` |
| Memory, in bytes | `with_max_alloc(n)` | disabled (`Engine::DEFAULT_MAX_ALLOC` is 128 MiB) | `LimitError::Memory` |
| Steps | `with_max_steps(n)` | disabled (`Engine::DEFAULT_MAX_STEPS` is ten million) | `LimitError::Steps` |

```rust
let engine = Engine::new(None)
    .with_max_rec(32)                 // nested function calls
    .with_max_alloc(16 * 1024 * 1024) // bytes per evaluation, or None
    .with_max_steps(1_000_000);       // steps per evaluation, or None
```

The memory and step budgets reset at each `evaluate`, `evalexpr`, `format` or function call made from outside an evaluation.

- **Memory.** Every operation that can build a value larger than its inputs checks the size of that value *before* allocating it.
- **Steps.** Evaluating an expression node, entering a function and rolling one die each cost a step.

Collections are reserved with `try_reserve`, so an allocation the system refuses fails with `Error::AllocationFailed`, with or without a memory limit.

### Live or cumulative memory

By default the memory limit is **cumulative**: every size checked during an evaluation adds up, and frees are ignored. To limit **live** memory instead, install the crate's tracking allocator as the global allocator:

```rust
#[global_allocator]
static ALLOCATOR: formulas::TrackingAllocator = formulas::TrackingAllocator::system();
```

It forwards to the system allocator (or to any allocator, with `TrackingAllocator::new`) and keeps a per-thread count of the bytes held. The engine detects it and measures an evaluation by how much that count grows: frees are refunded, and allocations the size checks miss count too. The cost is one thread-local update per allocation.

### Allocation-free evaluation

`engine.evalexpr_noalloc(&expr, &env)`, or an engine built with `with_allow_alloc(false)`, evaluates a parsed formula with allocations forbidden: the first operation that needs the heap fails with `LimitError::ForbiddenAllocation`.

## Serialization

`Value` implements serde, and `Expr` converts to and from `ExprSerializer`, which does too. Closures serialize with their captured values, built-ins by name and owner type, and objects by type name and properties.

Deserializing needs no engine: built-ins and objects come back unresolved. Evaluation restores them as it reads them, once per evaluation, with the engine's globals and registered types. `engine.restore_value`, `restore_expr` and `restore_env` restore everything up front, which suits formulas evaluated often and evaluation without allocations.
