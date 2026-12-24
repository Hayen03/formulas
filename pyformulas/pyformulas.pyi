"""Python bindings for `formulas`, a sandboxed expression language for tabletop tools."""

from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple, Union

from typing_extensions import TypeAlias, final

__all__ = [
    "Expr",
    "Type",
    "Function",
    "Object",
    "Env",
    "Engine",
    "FormulaError",
    "FormulaSyntaxError",
    "FormulaLimitError",
    "ForbiddenAllocationError",
    "FormulaUserError",
]

_Value: TypeAlias = Union[
    None, bool, int, float, str, "Char", List["_Value"], Dict["_Value", "_Value"], "Function", "Type", "Object", Any
]
"""A value returned by a formula. Exists only for type checkers."""

_ValueIn: TypeAlias = Union[
    None,
    bool,
    int,
    float,
    str,
    List["_ValueIn"],
    Tuple["_ValueIn", ...],
    Dict["_ValueIn", "_ValueIn"],
    "Function",
    "Type",
    "Object",
    "Char",
]
"""A value accepted by a formula. Tuples become lists; ints must fit in 64 bits.
Exists only for type checkers."""

_Scope: TypeAlias = Union["Env", Dict[str, _ValueIn]]
"""Variables for an evaluation: an `Env` or a dict. Exists only for type checkers."""

class FormulaError(ValueError):
    """A formula failed to compile or to evaluate.

    A `ValueError`, so code that catches `ValueError` keeps working. `str(error)` is the
    full message: the context, outermost first, then the message.
    """

    kind: str
    """The kind of error, such as `"DivisionByZero"` or `"UnknownVariable"`. The same
    as `kind` in the error a formula's `try` handler receives."""
    message: str
    """The message, without the context."""
    context: List[str]
    """Where the error happened, outermost first, such as `["Call `f`", ...]`."""
    data: Dict[str, Any]
    """Details that depend on the kind, such as `{"index": 5, "length": 3}` for
    `IndexOutOfBounds`. Empty for most kinds."""

class FormulaSyntaxError(FormulaError):
    """A formula that cannot be parsed. `kind` is `"Lexical"`, `"Syntax"` or `"UnclosedFormula"`."""

class FormulaLimitError(FormulaError):
    """An evaluation stopped by a limit of the engine. `kind` is `"StepLimit"`,
    `"AllocationLimit"`, `"AllocationFailed"`, `"RecursionLimit"` or `"ForbiddenAllocation"`."""

class ForbiddenAllocationError(FormulaLimitError):
    """An evaluation with `allow_alloc=False` that needed to allocate memory."""

class FormulaUserError(FormulaError):
    """An error raised by the formula itself, with `error(...)`."""

@final
class Env:
    """Variables, plus parents searched in order when a name is missing (like `ChainMap`).

    Parents are fixed at creation. Variables can change, and children see the changes.
    """

    builtins: ClassVar[Env]
    """The built-in functions, as a read-only scope. Writing to it raises `TypeError`."""

    def __new__(cls, *parents: _Scope, **vars: _ValueIn) -> Env:
        """Create a scope with the given parents and variables.

        Raises `FormulaError` if a variable name is not a valid identifier.
        """
    @staticmethod
    def namespaced(path: str, *parents: _Scope, **vars: _ValueIn) -> Env:
        """Like `Env(*parents, **vars)`, with this scope's own variables in the namespace
        `path`, such as `"geo"` or `"geo::units"`: formulas read them as `geo::x`. `""` is
        the root namespace, read as `x` and `::x`.

        Raises `ValueError` when a segment of `path` is not an identifier.
        """
    @property
    def namespace(self) -> Optional[str]:
        """The namespace of this scope's own variables: `""` for the root namespace, `None`
        when they are free."""
    def child(self, vars: Optional[Dict[str, _ValueIn]] = None, **kwargs: _ValueIn) -> Env:
        """Create a new scope with this one as its only parent."""
    def update(self, vars: Optional[Dict[str, _ValueIn]] = None, **kwargs: _ValueIn) -> None:
        """Set variables in this scope only."""
    @property
    def parents(self) -> List[Env]:
        """The parents, in lookup order."""
    def __getitem__(self, key: str, /) -> _Value:
        """Look `key` up through the parents, as a formula reads it: `"x"`, `"geo::x"` or
        `"::x"`. Raises `KeyError` if it is not defined."""
    def __setitem__(self, key: str, value: _ValueIn, /) -> None:
        """Set a variable in this scope only."""
    def __contains__(self, key: str, /) -> bool:
        """Whether `key` is defined here or in a parent."""

@final
class Engine:
    """Evaluates formulas. Owns the random generator, the globals and the resource limits."""

    def __new__(
        cls,
        seed: Optional[int] = None,
        *,
        globals: Optional[_Scope] = None,
        builtins: bool = True,
        max_steps: Optional[int] = None,
        max_mem: Optional[int] = None,
        max_rec: Optional[int] = None,
        allow_alloc: Optional[bool] = None,
    ) -> Engine:
        """Create an engine.

        - `seed`: seed for dice and random functions; `None` seeds from the OS.
        - `globals`: variables visible to every evaluation, copied now.
        - `builtins`: put the built-in functions behind `globals`. With `False`, the `time` namespace is left out too.
        - `max_steps`, `max_mem` (bytes): limits per evaluation; `None` or `0` means none.
        - `max_rec`: maximum depth of nested function calls (default 32).
        - `allow_alloc`: if `False`, every evaluation forbids allocations (default `True`).
        """
    def register(self, cls: type, name: Optional[str] = None) -> None:
        """Make the Python class `cls` a formula type, named `name` or `cls.__name__`.
        `name` may be a path, such as `"geo::Point"`, to put the type in a namespace.

        Formulas call it to construct instances; its operators, public attributes and
        public classmethods and staticmethods are available to formulas.
        Raises `ValueError` for a name with a segment that is not an identifier, a keyword
        or a built-in type name, or that is registered already.
        """
    def add_global(self, path: str, value: _ValueIn) -> None:
        """Bind `value` to the global `path`, such as `"geo::origin"`, creating its
        namespace if needed. A path of one name binds a global of the root namespace.

        Raises `ValueError` when a segment of `path` is not an identifier.
        """
    def eval(self, expr: Union[str, Expr], env: Optional[_Scope] = None, allow_alloc: bool = True, **vars: _ValueIn) -> _Value:
        """Evaluate a formula and return its value.

        - `allow_alloc`: if `False`, the evaluation forbids allocations (other than those required to process the formula and environment).

        Keyword arguments are added in a scope on top of `env`.
        Raises `FormulaSyntaxError` for syntax errors and `FormulaError` (or a subclass)
        for evaluation errors. An exception raised by a wrapped Python function is raised
        again as itself.
        """
    def fmt(self, expr: Union[str, Expr], env: Optional[_Scope] = None, allow_alloc: bool = True, **vars: _ValueIn) -> str:
        """Evaluate text with `${...}` substitutions and return the result.

        - `allow_alloc`: if `False`, the evaluation forbids allocations (other than those required to process the formula and environment).

        Keyword arguments are added in a scope on top of `env`.
        Raises `FormulaSyntaxError` for syntax errors and `FormulaError` (or a subclass)
        for evaluation errors. An exception raised by a wrapped Python function is raised
        again as itself.
        """

@final
class Expr:
    """A parsed formula, to evaluate many times without parsing it again."""

    @property
    def source(self) -> str:
        """The source text."""
    @staticmethod
    def compile_expr(source: str) -> Expr:
        """Parse a formula. Raises `FormulaSyntaxError` on a syntax error."""
    @staticmethod
    def compile_fmt(source: str) -> Expr:
        """Parse text with `${...}` substitutions. Raises `FormulaSyntaxError` on a syntax error."""

@final
class Function:
    """A formula function: a built-in, a formula closure or a wrapped Python callable.

    It cannot be called from Python, but it can be passed back into a formula.
    """

    @staticmethod
    def wrap(name: str, f: Callable[..., _ValueIn]) -> Function:
        """Make `f` callable from formulas.

        `name` is shown in error messages. An exception raised by `f` ends the
        evaluation and is raised again by `eval` or `fmt` as itself. On Python 3.11+,
        a note on it says where in the formula it happened. A formula's `try` catches
        it, with the kind `"Host"`.
        """

@final
class Char:
    """A formula character. Formulas give their characters back as `Char`, and take one
    wherever a character is expected; a Python `str` always becomes a formula string.

    Compares with characters and strings as the string holding only it, as formulas do:
    `Char("a") == "a"` and `Char("a") < "b"`. Hashes like that string."""

    def __init__(self, value: Union[str, int], /) -> None:
        """A string of one character, or a code point. Raises `ValueError` for any other
        length or for an integer that is not a Unicode scalar value."""
    def __int__(self) -> int:
        """The code point."""
    def __eq__(self, other: object, /) -> bool: ...
    def __lt__(self, other: Union[Char, str], /) -> bool: ...
    def __le__(self, other: Union[Char, str], /) -> bool: ...
    def __gt__(self, other: Union[Char, str], /) -> bool: ...
    def __ge__(self, other: Union[Char, str], /) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Object:
    """An object of a custom type defined in Rust. It cannot be built from Python, but it can
    be compared, hashed and passed back into a formula."""

    @property
    def type_name(self) -> str:
        """The name of the object's type, such as `"Point"`."""
    @property
    def is_resolved(self) -> bool:
        """`False` for a deserialized object that no engine has rebuilt yet."""
    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Type:
    """A formula type such as `int`, or a custom type such as `Point`. Equal to its constant
    and to the matching Python type, or for a custom type to a Python class with its name."""

    INT: ClassVar[Type]
    FLOAT: ClassVar[Type]
    STRING: ClassVar[Type]
    CHAR: ClassVar[Type]
    BOOL: ClassVar[Type]
    NULL: ClassVar[Type]
    LIST: ClassVar[Type]
    DICT: ClassVar[Type]
    FUNC: ClassVar[Type]
    TYPE: ClassVar[Type]

    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...
