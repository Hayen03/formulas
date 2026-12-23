# Formulas

A small, sandboxed expression language for tabletop tools, embedded in Rust: dice, arithmetic, lists, dictionaries, strings, functions and comprehensions.

```text
2d6 + strength                          dice notation
[x * 2 for x in range(5) if x % 2]      comprehensions
fn a, b -> a ** 2 + b ** 2              first-class functions
Level ${level + 1}                      text with substitutions, for Engine::format
```

The full syntax is in [`syntax.pdf`](syntax.pdf). Python bindings live in [`pyformulas/`](pyformulas/).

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

Every fallible function returns `formulas::Result`, with the single error type `formulas::Error`. Errors gather context as they pass through formulas and calls:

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

## Resource limits

A formula a few characters long can describe enormous work: `range(10**12)`, `'x' * 10**12`, or a recursive function that branches at every call. Each top-level evaluation is therefore bounded:

| Limit | Set with | Default | Error |
| --- | --- | --- | --- |
| Call depth | `with_max_rec(n)` | 32 | `Error::RecursionLimit` |
| Memory, in bytes | `with_max_alloc(n)` | disabled (`Engine::DEFAULT_MAX_ALLOC` is 128 MiB) | `Error::AllocationLimit` |
| Steps | `with_max_steps(n)` | disabled (`Engine::DEFAULT_MAX_STEPS` is ten million) | `Error::StepLimit` |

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

`engine.evalexpr_noalloc(&expr, &env)`, or an engine built with `with_allow_alloc(false)`, evaluates a parsed formula with allocations forbidden: the first operation that needs the heap fails with `Error::ForbiddenAllocation`.

## Serialization

`Value` implements serde, and `Expr` converts to and from `ExprSerializer`, which does too. Closures serialize with their captured values, and built-ins by name; a deserialized built-in resolves its name among the engine globals when it is called.
