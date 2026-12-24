# pyformulas

Python bindings for [`formulas`](https://github.com/Hayen03/formulas), a small sandboxed expression language for tools: dice, arithmetic, lists, dictionaries, strings, functions and comprehensions. The language itself is described in [`syntax.pdf`](../syntax.pdf).

```python
from pyformulas import Engine

engine = Engine(seed=42)
engine.eval("level * 2 + max(1, 4)", level=3)   # 10
engine.eval("2d6 + bonus", bonus=1)             # dice roll, 3..13
engine.fmt("Level ${level + 1}", level=3)       # 'Level 4'
```

## Installation

You need a Rust toolchain and [maturin](https://www.maturin.rs). From the `pyformulas/` folder, with your virtual environment active:

```bash
maturin develop --release   # build and install into the active environment
```

To build a wheel instead, run `maturin build --release`, then `pip install` the file it writes to `target/wheels/`.

## Evaluating

```python
engine.eval(expr, env=None, **vars)   # -> the formula's value
engine.fmt(text, env=None, **vars)    # -> str
```

- `expr` is a formula, either as a `str` or as a compiled `Expr` (see [Compiling once](#compiling-once)).
- `text` is text with `${...}` substitutions, either as a `str` or as an `Expr` from `Expr.compile_fmt`. When the whole text is a single `${...}`, its value is formatted on its own: `fmt("${level + 1}", level=3)` gives `'4'`.
- `env` holds the variables: an `Env`, a `dict`, or nothing.
- Keyword arguments are added in a scope on top of `env`, so they hide variables of the same name without changing `env`.

```python
engine.eval("x * 2", {"x": 21})            # 42
engine.eval("round + extra", scene, extra=1)
```

## Environments

An `Env` holds variables. It can have **parents**, which are searched in order when a name isn't found in the `Env` itself, like `collections.ChainMap`.

```python
from pyformulas import Env

hero  = Env(level=3, name="Ayla")
party = Env(level=1, gold=120)
scene = Env(hero, party, round=2)          # Env(*parents, **vars)

engine.eval("[name, level, gold, round]", scene)   # ['Ayla', 3, 120, 2]: `level` comes from hero

hero["level"] = 4                          # parents are live: children see the change
engine.eval("level", scene)                # 4

turn = scene.child(round=3)                # new scope on top of `scene`
engine.eval("round", turn)                 # 3
engine.eval("round", scene)                # 2: `scene` is unchanged
```

| Operation | Effect |
| --- | --- |
| `Env(*parents, **vars)` | New scope. Each parent is an `Env` or a `dict`. |
| `env.child(vars=None, **kwargs)` | New scope with `env` as its only parent. |
| `env[name]`, `name in env` | Looks the name up through the parents, as a formula reads it: `"x"`, `"geo::x"`, `"::x"`. Missing names raise `KeyError`. |
| `Env.namespaced(path, *parents, **vars)` | New scope whose own variables are in the namespace `path`: `Env.namespaced("geo", origin=0)` is read as `geo::origin`. `""` is the root namespace, read as `x` and `::x`. |
| `env[name] = value`, `env.update(vars=None, **kwargs)` | Sets variables in this scope only. |
| `env.parents` | The list of parents. It can't change after creation, so cycles are impossible. |
| `Env.builtins` | The built-in functions, as a read-only scope. Setting a variable in it raises `TypeError`. |

Variable names must be valid identifiers. Anything else raises `FormulaError` (see [Errors](#errors)).

## Engine

```python
Engine(seed=None, *, globals=None, builtins=True, max_steps=None, max_mem=None, max_rec=None)
```

| Argument | Meaning |
| --- | --- |
| `seed` | Seed for dice and other random functions. Engines with the same seed roll the same results. `None` seeds from the OS. |
| `globals` | An `Env` or `dict` visible to every evaluation, searched after the evaluation's own `env`. |
| `builtins` | Put the built-in functions behind `globals`. With `False`, only `globals` is available, so even `max` and `time::date` are unknown. |
| `max_steps` | Maximum work per evaluation. One step is one expression node, one function call or one die rolled. |
| `max_mem` | Maximum memory per evaluation, in bytes. |
| `max_rec` | Maximum depth of nested function calls. The default is 32. |

`globals` is copied when the engine is created: later changes to that `Env` aren't seen by the engine. To change globals, create a new engine, or pass the variables through `env` instead.

`engine.add_global(path, value)` binds a global in a namespace, creating it if needed: after `engine.add_global("geo::origin", 0)`, formulas read `geo::origin`. The date and time functions live in the `time` namespace: `time::date(2026, 12, 24)`, `time::fmt(t, "%F %T")`.

### Resource limits

**Without `max_steps` and `max_mem`, evaluations are unlimited.** Passing `None` or `0` both mean no limit. If formulas come from users, set both:

```python
engine = Engine(max_steps=1_000_000, max_mem=16 * 1024 * 1024)
engine.eval("range(10**9)")    # FormulaLimitError: ... Memory limit exceeded: ...
```

## Compiling once

`eval` and `fmt` parse a string every time they're called. To evaluate the same formula many times, compile it once:

```python
from pyformulas import Expr

damage = Expr.compile_expr("2d6 + strength")
line   = Expr.compile_fmt("${name} has ${gold} gold")

engine.eval(damage, strength=2)
engine.fmt(line, name="Ayla", gold=120)    # 'Ayla has 120 gold'
str(damage)                                # '2d6 + strength', the source text
repr(damage)                               # the parsed tree
```

Compiling checks the syntax, so `compile_expr` is also a quick way to validate a formula. A syntax error raises `FormulaSyntaxError`.

## Python functions

To make a Python function callable from formulas, wrap it with `Function.wrap(name, callable)`, then pass it like any other variable:

```python
from pyformulas import Function

def advantage(a, b):
    return max(a, b)

engine = Engine(globals={"advantage": Function.wrap("advantage", advantage)})
engine.eval("advantage(3, max(1, 7))")
```

- Arguments arrive as Python values, and the return value is converted back (see [Values](#values)).
- `name` is shown in error messages. Use the same name as the variable.
- An exception raised by the function ends the evaluation, and `eval` or `fmt` raises that same exception again: a `ZeroDivisionError` stays a `ZeroDivisionError`. On Python 3.11 and later, a note on the exception says where in the formula it happened. A formula's `try` catches it, with the kind `"Host"`.
- Wrapped functions don't count against `max_steps` or `max_mem`.

## Python classes

To make a Python class a formula type, register it with `engine.register(cls, name=None)`. Formulas call it to construct instances, and its instances pass through formulas whole:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Point:
    x: int
    y: int

    def __add__(self, other):
        return Point(self.x + other.x, self.y + other.y)

    @classmethod
    def origin(cls):
        return cls(0, 0)

engine = Engine()
engine.register(Point)
engine.eval("Point(1, 2) + Point.origin()")  # Point(x=1, y=2)
```

- `name` defaults to `cls.__name__`. It must be an identifier, and not a keyword or a built-in type name. A path puts the type in a namespace: `engine.register(Point, "geo::Point")` makes formulas call `geo::Point(1, 2)`.
- Operators call the dunder methods: `+` calls `__add__`, then the other operand's `__radd__` when that returns `NotImplemented`. `x in obj` calls `__contains__`, `obj[i]` and slices call `__getitem__`, and `if obj` calls `__bool__`.
- `obj.name` reads a public attribute; a method becomes a function. Attributes starting with `_` stay hidden from formulas. Public classmethods and staticmethods are members of the type: `Point.origin()`.
- `int(obj)`, `str(obj)` and the other built-in types call the Python type of the same name.
- Equality, dictionary keys and sorting use `__eq__`, `__hash__` and `__lt__`. Objects Python can't hash are compared by identity.
- Every engine recognizes the instances of a registered class, but only the engines that registered it can construct them.
- Instances run Python code, so they allocate even when `allow_alloc` is `False`.

## Errors

Formula errors raise `FormulaError`, or one of its subclasses:

| Exception | Raised for |
| --- | --- |
| `FormulaError` | Any formula error. A subclass of `ValueError`. |
| `FormulaSyntaxError` | A formula that can't be parsed. |
| `FormulaLimitError` | An evaluation stopped by `max_steps`, `max_mem` or `max_rec`. |
| `ForbiddenAllocationError` | An evaluation with `allow_alloc=False` that needed memory. A subclass of `FormulaLimitError`. |
| `FormulaUserError` | An error raised by the formula itself, with `error(...)`. |

Each exception describes the error without parsing its message:

```python
from pyformulas import FormulaError

try:
    engine.eval("[1, 2, 3][5]")
except FormulaError as error:
    error.kind       # 'IndexOutOfBounds', the same kind a formula's `try` handler sees
    error.data       # {'index': 5, 'length': 3}: details that depend on the kind
    error.message    # the message, without the context
    error.context    # where it happened, outermost first
    str(error)       # the context, then the message
```

## Values

| Formula | Python |
| --- | --- |
| `null` | `None` |
| `true` / `false` | `bool` |
| int (64-bit) | `int`. A Python `int` outside the 64-bit range raises `OverflowError`. |
| float | `float` |
| string | `str` |
| character (`c'a'`) | `Char`, built from Python as `Char("a")` or `Char(97)`. It compares with strings as the string holding only it: `Char("a") == "a"`. A Python `str` always becomes a formula string. |
| list | `list`. Tuples are also accepted and become lists. |
| dictionary | `dict` |
| function | `Function` |
| type (`int`, `str`, ...) | `Type` |
| object of a registered class | that object |
| object of a Rust type | `Object` |

- **Results are copies.** Changing a returned list or dict doesn't affect the engine.
- **`Function`** values returned by a formula (`engine.eval("max")`) can't be called from Python, but they can be passed back into a formula: `engine.eval("f(1, 2)", f=f)`.
- **`Type`** values compare equal to the matching `Type` constant (`Type.INT`, `Type.FLOAT`, `Type.STRING`, `Type.BOOL`, `Type.NULL`, `Type.LIST`, `Type.DICT`, `Type.FUNC`, `Type.TYPE`) and to the matching Python type: `engine.eval("int") == int` is `True`.
- **Instances of a registered class** (see [Python classes](#python-classes)) come back as the same objects.
- **Other Python objects** raise `TypeError: Unsupported type`.
