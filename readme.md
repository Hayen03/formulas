# Formulas

A small crate to parse and evaluate expression.

While not a true programming languages, it allows some pretty funky stuffs.

The full syntax is in the `syntax.pdf` document.

## Usage

Create a mutable `FormulaEngine` with `FormulaEngine::new(None)`, or pass `Some(seed)` for reproducible random operations. The engine includes the default builtin functions. Supply your own variables through an `Env`, inserting each value as an `EvalValue`.

To parse a formula without running it, tokenize the source with `Tokenizer::new(source).tokenize()`, then call `Parser::new(tokens).parse()`. This returns an `Expr` syntax tree and checks the complete expression's syntax; variable lookup and type checking happen during evaluation. If you only need validation, use `validate_formula_syntax(source)`.

Call `engine.evaluate(source, &env)` to evaluate a formula and receive an `EvalValue`. This method handles parsing itself and caches the parsed expression, so separate parsing is optional. Reuse the engine to evaluate the same formula with updated variables; results are recalculated on every call.

`engine.evalexpr(expr, &env)` can be used to evaluate an already parsed expression with a given environment.

```rust
use formulas::{Env, EvalValue, FormulaEngine, Parser, Tokenizer};

fn main() -> formulas::Result<()> {
    let mut engine = FormulaEngine::new(Some(42));
    let mut env = Env::new();
    env.insert("price", EvalValue::Int(12));
    env.insert("quantity", EvalValue::Int(3));

    let source = "price * quantity";

    // Optional: inspect the syntax tree without evaluating it.
    let tokens = Tokenizer::new(source).tokenize()?;
    let expression = Parser::new(tokens).parse()?;
    println!("Parsed: {expression}");

    let result = engine.evaluate(source, &env)?;
    assert_eq!(result, EvalValue::Int(36));

    env.insert("quantity", EvalValue::Int(4));
    assert_eq!(engine.evaluate(source, &env)?, EvalValue::Int(48));
    Ok(())
}
```

Parsing and evaluation return `formulas::Result`, so errors can be propagated with `?`. To handle a specific error, match on `error.without_context()`; format it with `format!("{error:#}")` to include the diagnostic context.

## Custom Builtin Functions

To make your custom builtin functions, first create an `Env`:

```rust
let mut env = Env::new();
```

Then wrap your custom function in an `EvalValue` and add it to the env. Its signature must be `fn (&[EvalValue], &mut FormulaEngine, &Env) -> Result<EvalValue>`:

```rust
let (key, f) = EvalValue::func("name", func);
env.insert(key, f);
```

Finally, pass the new global env to the engine. You can set the default global env as a parent if you still want to keep those functions:

```rust
let formula = FormulaEngine::new(None).with_globals(env.with_parent(&GLOBAL_ENV))
```

## Resource limits

Formulas can describe far more data and work than they spell out: `range(10**12)` or `'x' * 10**12` are a few characters long, and so is a recursive function that branches at every call. So that a formula fails with an error instead of exhausting the host, each top-level evaluation has two limits. Both reset at the next `evaluate`, `evalexpr`, `format` or function call made from outside an evaluation, and both can be turned off with `None`.

- **Memory**, The default limit is 128MB (`DEFAULT_MAX_ALLOC`), but it is turned off at creation. Every operation that can build a value larger than its inputs checks the size of what it is about to build *before* allocating it, and fails with `Error::AllocationLimit` past the limit.
- **Steps**, ten million by default (`DEFAULT_MAX_STEPS`), but it is turned off at creation. Evaluating an expression node, entering a function, or rolling one die each cost a step. Past the limit, evaluation fails with `Error::StepLimit`.

```rust
let engine = FormulaEngine::new(None)
    .with_max_rec(32)                 // nested function calls
    .with_max_alloc(16 * 1024 * 1024) // bytes per evaluation, or None
    .with_max_steps(1_000_000);       // steps per evaluation, or None
```

Even with the memory limit turned off, collections are reserved with `try_reserve`, so an allocation the system refuses becomes `Error::AllocationFailed` instead of aborting the program.

### Live or cumulative memory

By default the memory limit is **cumulative**: every size checked during an evaluation is added up, and memory freed along the way is not given back. For the limit to apply to **live** memory instead, install the crate's tracking allocator as the program's global allocator:

```rust
#[global_allocator]
static ALLOCATOR: formulas::TrackingAllocator = formulas::TrackingAllocator::system();
```

It forwards to the system allocator (or any allocator, with `TrackingAllocator::new`) and keeps a per-thread count of the bytes currently held. The engine detects it automatically and measures an evaluation by how much that count has grown since the evaluation started, so freed memory no longer counts and allocations the size checks do not know about are included. The cost is one thread-local update per allocation.

### Custom builtins

A custom builtin that builds large values should do the same as the built-in ones: call `engine.charge_alloc(bytes)?` before allocating, or get its vector from `engine.try_vec(capacity)?`, which also reports a refused allocation as `Error::AllocationFailed` instead of aborting. A builtin that loops many times without evaluating formula code should call `engine.charge_steps(n)?`.
