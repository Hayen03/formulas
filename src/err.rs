//! Typed formula errors and their diagnostic context.
//!
//! An error that passes through formulas and function calls gathers
//! [`Error::Context`] layers. Match on [`Error::without_context`] to reach the underlying
//! variant. [`Error::chain`] and alternate display (`format!("{error:#}")`) show the context.
//!
//! ```
//! use formulas::{parse_next, Error, SyntaxError};
//!
//! let error = parse_next("1 +").unwrap_err();
//! assert!(matches!(error.without_context(), Error::Syntax {
//!     kind: SyntaxError::ExpectedExpression { .. }, ..
//! }));
//! ```

use indexmap::IndexMap;

use std::{
    borrow::Cow, cell::Cell, error::Error as StdError, fmt, num::{ParseFloatError, ParseIntError}, sync::Arc,
};

/// A diagnostic message. A fixed message, or a string the formula already holds, is
/// stored without allocating; only formatted messages are owned.
///
/// It dereferences to `str` and compares with `&str`.
#[derive(Clone)]
pub enum Message {
    /// A fixed message, or a format string kept unformatted because the evaluation forbids
    /// allocations.
    Static(&'static str),
    /// A formatted message.
    Owned(String),
    /// A string shared with the formula, such as the argument of `error`.
    Shared(Arc<str>),
}

impl std::ops::Deref for Message {
    type Target = str;
    fn deref(&self) -> &str {
        match self {
            Self::Static(message) => message,
            Self::Owned(message) => message,
            Self::Shared(message) => message,
        }
    }
}

impl From<Message> for Value {
    fn from(message: Message) -> Self {
        Self::String(message.arc())
    }
}

impl From<&'static str> for Message {
    fn from(message: &'static str) -> Self {
        Self::Static(message)
    }
}

impl From<String> for Message {
    fn from(message: String) -> Self {
        Self::Owned(message)
    }
}

impl From<Arc<str>> for Message {
    fn from(message: Arc<str>) -> Self {
        Self::Shared(message)
    }
}

impl From<Cow<'static, str>> for Message {
    fn from(message: Cow<'static, str>) -> Self {
        match message {
            Cow::Borrowed(message) => Self::Static(message),
            Cow::Owned(message) => Self::Owned(message),
        }
    }
}

impl fmt::Display for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self)
    }
}

impl fmt::Debug for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

/// Messages compare by content, however they are stored.
impl PartialEq for Message {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl PartialEq<str> for Message {
    fn eq(&self, other: &str) -> bool {
        &**self == other
    }
}

impl PartialEq<&str> for Message {
    fn eq(&self, other: &&str) -> bool {
        &**self == *other
    }
}

impl Message {
    pub fn arc(self) -> Arc<str> {
        match self {
            Self::Static(message) => Arc::from(message),
            Self::Owned(message) => Arc::from(message),
            Self::Shared(message) => message,
        }
    }
}

thread_local! {
    // Set while the current thread runs an evaluation that forbids allocations. Error
    // construction reads it to stay allocation-free: messages keep their unformatted
    // template, and diagnostic context is not attached.
    static ALLOC_FORBIDDEN: Cell<bool> = const { Cell::new(false) };
}

/// Whether the evaluation running on this thread forbids allocations.
pub(crate) fn alloc_forbidden() -> bool {
    ALLOC_FORBIDDEN.get()
}

/// Sets whether allocations are forbidden on this thread, returning the previous setting.
pub(crate) fn set_alloc_forbidden(forbidden: bool) -> bool {
    ALLOC_FORBIDDEN.replace(forbidden)
}

/// The result type of parsing, evaluation and built-in functions.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Classifies evaluation and conversion failures.
#[derive(Clone, Debug, PartialEq)]
pub enum EvalError {
    /// A value could not be read as a number.
    InvalidNumber,
    /// A value without a serialized form.
    NonSerializableValue,
}
impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvalError::InvalidNumber => write!(f, "Invalid number"),
            EvalError::NonSerializableValue => write!(f, "Value cannot be serialized"),
        }
    }
}
impl std::error::Error for EvalError {}

/// A failure to tokenize the source. Positions count Unicode scalar values.
#[derive(Debug, Clone, PartialEq)]
pub enum LexError {
    /// A character that starts no token, such as `@` or `#`.
    UnexpectedCharacter(char),
    /// A single `?`. Only the null-coalescing `??` uses it.
    LoneQuestionMark,
    /// A radix prefix (`0x`, `0o`, `0b`) with no digits after it.
    MissingDigits {
        radix: u32,
    },
    /// A digit outside the literal's base, as in `0b102`.
    InvalidDigit {
        radix: u32,
    },
    /// An integer literal outside the `i64` range. `literal` is the source text.
    InvalidInteger {
        literal: String,
        source: ParseIntError,
    },
    /// A float literal Rust's parser rejects. `literal` is the source text.
    InvalidFloat {
        literal: String,
        source: ParseFloatError,
    },
    /// An escape cut short by the end of the source, inside a string: a lone backslash, or a
    /// `\u` followed by fewer than four characters.
    IncompleteEscape,
    /// A string whose closing quote is missing.
    UnterminatedString,
    /// A character literal (`c'a'`) holding no character or several. `literal` is its text,
    /// without the quotes.
    InvalidChar {
        literal: String,
    },
    /// A missing name where one is required, for example after `$` or `.`.
    ExpectedIdentifier,
    /// A malformed `\u{...}` escape: bad hex digits (`source` is the parse error), or a
    /// code point outside the Unicode scalar values (`source` is `None`).
    InvalidUnicodeEscape {
        literal: String,
        source: Option<ParseIntError>,
    },
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedCharacter(character) => {
                write!(f, "Unexpected character in formula: '{character}'")
            }
            Self::LoneQuestionMark => write!(f, "A single '?' is invalid; use '??'"),
            Self::MissingDigits { radix } => {
                write!(f, "Base-{radix} literal contains no digits")
            }
            Self::InvalidDigit { radix } => {
                write!(f, "Invalid digit in base-{radix} literal")
            }
            Self::InvalidInteger { literal, .. } => {
                write!(f, "Invalid or out-of-range integer literal: {literal}")
            }
            Self::InvalidFloat { literal, .. } => {
                write!(f, "Invalid float literal: {literal}")
            }
            Self::IncompleteEscape => write!(f, "Incomplete escape sequence in string"),
            Self::UnterminatedString => write!(f, "Unterminated string in formula"),
            Self::InvalidChar { literal } => {
                write!(f, "A character literal holds exactly one character, got '{literal}'")
            }
            Self::ExpectedIdentifier => write!(f, "Expected an identifier"),
            Self::InvalidUnicodeEscape { literal, .. } => {
                write!(f, "Invalid Unicode escape sequence: {literal}")
            }
        }
    }
}

impl StdError for LexError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::InvalidInteger { source, .. } => Some(source),
            Self::InvalidFloat { source, .. } => Some(source),
            Self::InvalidUnicodeEscape { source: Some(source), .. } => Some(source),
            Self::InvalidUnicodeEscape { source: None, .. } => None,
            _ => None,
        }
    }
}

impl LexError {
    /// The error as a formula dictionary `{kind, data}`, where `kind` is the variant name
    /// (`"UnterminatedString"`) and `data` holds its fields. Part of [`Error::to_dict`].
    pub fn to_dict(&self) -> Value {
        let mut dict = IndexMap::new();
        let mut data = IndexMap::new();
        let kind = match self {
            Self::UnexpectedCharacter(c) => {
                data.insert(Key("character".into()), Value::String(c.to_string().into()));
                "UnexpectedCharacter"
            },
            Self::LoneQuestionMark => "LoneQuestionMark",
            Self::MissingDigits { radix } => {
                data.insert(Key("radix".into()), Value::Int(*radix as i64));
                "MissingDigits"
            },
            Self::InvalidDigit { radix } => {
                data.insert(Key("radix".into()), Value::Int(*radix as i64));
                "InvalidDigit"
            },
            Self::InvalidInteger { literal, .. } => {
                data.insert(Key("literal".into()), Value::String(literal.clone().into()));
                "InvalidInteger"
            },
            Self::InvalidFloat { literal, .. } => {
                data.insert(Key("literal".into()), Value::String(literal.clone().into()));
                "InvalidFloat"
            },
            Self::IncompleteEscape => "IncompleteEscape",
            Self::UnterminatedString => "UnterminatedString",
            Self::InvalidChar { literal } => {
                data.insert(Key("literal".into()), Value::String(literal.clone().into()));
                "InvalidChar"
            },
            Self::ExpectedIdentifier => "ExpectedIdentifier",
            Self::InvalidUnicodeEscape { .. } => "InvalidUnicodeEscape",
        };
        dict.insert(Key("kind".into()), Value::String(kind.into()));
        dict.insert(Key("data".into()), Value::dict(Dict::from(data)));
        Value::dict(Dict::from(dict))
    }
}

/// A grammar error in the token stream.
#[derive(Debug, Clone, PartialEq)]
pub enum SyntaxError {
    /// A complete formula was parsed but tokens remain, as in `1 2`.
    TrailingToken { found: Token },
    /// An operand is missing, as in `1 +` or `(,)`.
    ExpectedExpression { found: Token },
    /// A specific punctuation token was required, such as a closing `)` or `]`.
    ExpectedToken { expected: Token, found: Token },
    /// A specific keyword was required, such as the `in` of a comprehension or the `else` of
    /// an `if`.
    ExpectedKeyword { expected: String, found: Token },
    /// A binding position (after `let`, `fn` or `for`) holds something other than a name or a
    /// list pattern.
    ExpectedBinding { found: Token },
    /// The token after `.` is neither a name nor a non-negative integer.
    ExpectedProperty { found: Token },
    /// The token after `::` in a path is not a name.
    ExpectedPathSegment { found: Token },
    /// A binding uses a reserved word or an invalid name.
    InvalidBinding { name: String },
    /// The same name is bound twice in one set of patterns, as in `fn x, x -> x`.
    DuplicateBinding { name: String },
    /// A list pattern has more than one rest capture (`*rest` or `*_`).
    MultipleRestPatterns,
}

impl fmt::Display for SyntaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TrailingToken { found } => {
                write!(f, "Unexpected token after the end of the formula: {found:?}")
            }
            Self::ExpectedExpression { found } => write!(f, "Expected an expression, got: {found:?}"),
            Self::ExpectedToken { expected, found } => {
                write!(f, "Expected token: {expected:?}, got: {found:?}")
            }
            Self::ExpectedKeyword { expected, found } => {
                write!(f, "Expected keyword: {expected}, got: {found:?}")
            }
            Self::ExpectedBinding { found } => {
                write!(f, "Expected a name or list pattern, got {found:?}")
            }
            Self::ExpectedProperty { found } => write!(
                f,
                "Expected a property name or index after '.', got: {found:?}"
            ),
            Self::ExpectedPathSegment { found } => write!(
                f,
                "Expected a name after '::', got: {found:?}"
            ),
            Self::InvalidBinding { name } => write!(
                f,
                "Reserved or invalid name in binding pattern: {name}"
            ),
            Self::DuplicateBinding { name } => write!(
                f,
                "Name declared twice in binding patterns: {name}"
            ),
            Self::MultipleRestPatterns => write!(
                f,
                "A list pattern can contain only one rest capture"
            ),
        }
    }
}

impl StdError for SyntaxError {}

impl SyntaxError {
    /// The error as a formula dictionary `{kind, data}`, where `kind` is the variant name and
    /// `data` holds its fields, with tokens rendered as text. Part of [`Error::to_dict`].
    pub fn to_dict(&self) -> Value {
        let mut dict = IndexMap::new();
        let mut data = IndexMap::new();
        let kind = match self {
            Self::TrailingToken { found } => {
                data.insert(Key("found".into()), Value::String(found.to_string().into()));
                "TrailingToken"
            },
            Self::ExpectedExpression { found } => {
                data.insert(Key("found".into()), Value::String(found.to_string().into()));
                "ExpectedExpression"
            },
            Self::ExpectedToken { expected, found } => {
                data.insert(Key("expected".into()), Value::String(expected.to_string().into()));
                data.insert(Key("found".into()), Value::String(found.to_string().into()));
                "ExpectedToken"
            },
            Self::ExpectedKeyword { expected, found } => {
                data.insert(Key("expected".into()), Value::String(expected.clone().into()));
                data.insert(Key("found".into()), Value::String(found.to_string().into()));
                "ExpectedKeyword"
            },
            Self::ExpectedBinding { found } => {
                data.insert(Key("found".into()), Value::String(found.to_string().into()));
                "ExpectedBinding"
            },
            Self::ExpectedProperty { found } => {
                data.insert(Key("found".into()), Value::String(found.to_string().into()));
                "ExpectedProperty"
            },
            Self::ExpectedPathSegment { found } => {
                data.insert(Key("found".into()), Value::String(found.to_string().into()));
                "ExpectedPathSegment"
            },
            Self::InvalidBinding { name } => {
                data.insert(Key("name".into()), Value::String(name.clone().into()));
                "InvalidBinding"
            },
            Self::DuplicateBinding { name } => {
                data.insert(Key("name".into()), Value::String(name.clone().into()));
                "DuplicateBinding"
            },
            Self::MultipleRestPatterns => "MultipleRestPatterns",
        };
        dict.insert(Key("kind".into()), Value::String(kind.into()));
        dict.insert(Key("data".into()), Value::dict(Dict::from(data)));
        Value::dict(Dict::from(dict))
    }
}

/// The accepted number of arguments, including a method's receiver when present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgumentCount {
    /// Exactly this many.
    Exactly(usize),
    /// This many or more (variadic functions).
    AtLeast(usize),
    /// From `min` to `max` inclusive (optional arguments).
    Between { min: usize, max: usize },
}

impl fmt::Display for ArgumentCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exactly(count) => write!(f, "{count}"),
            Self::AtLeast(count) => write!(f, "at least {count}"),
            Self::Between { min, max } => write!(f, "{min} to {max}"),
        }
    }
}

impl ArgumentCount {
    /// The count as a formula dictionary `{kind, data}`, for example
    /// `{kind: "Between", data: {min: 1, max: 2}}`. Part of [`Error::to_dict`].
    pub fn to_dict(&self) -> Value {
        let mut dict = IndexMap::new();
        let mut data = IndexMap::new();
        let kind = match self {
            Self::Exactly(count) => {
                data.insert(Key("count".into()), Value::Int(*count as i64));
                "Exactly"
            }
            Self::AtLeast(count) => {
                data.insert(Key("count".into()), Value::Int(*count as i64));
                "AtLeast"
            }
            Self::Between { min, max } => {
                data.insert(Key("min".into()), Value::Int(*min as i64));
                data.insert(Key("max".into()), Value::Int(*max as i64));
                "Between"
            }
        };
        dict.insert(Key("kind".into()), Value::String(kind.into()));
        dict.insert(Key("data".into()), Value::dict(Dict::from(data)));
        Value::dict(Dict::from(dict))
    }
}

/// A formula failure. [`Error::Context`] layers keep the underlying variant; reach it
/// with [`Error::without_context`].
///
/// Related failures are grouped: [`Error::Arithmetic`], [`Error::Lookup`],
/// [`Error::Conversion`], [`Error::Limit`], [`Error::Obj`] and [`Error::Registry`] each hold
/// an enum of their own. Functions that can only fail one way return that enum, which `?`
/// converts into an `Error`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// The source could not be split into tokens. `position` counts characters from the
    /// start of the source.
    Lexical {
        position: usize,
        kind: LexError,
    },
    /// The tokens do not form a valid formula. `token_index` is a zero-based token offset,
    /// counting the tokens dice notation expands to (`2d6` reads as `dice(2, 6)`).
    Syntax {
        token_index: usize,
        kind: SyntaxError,
    },
    /// An unclosed formula in a format string, such as `${...` without its `}`.
    UnclosedFormula,
    /// The joker `_` outside a partial application, or as a `$_` substitution.
    InvalidJoker,
    /// A variable name that is not a valid identifier, given to an [`Env`](crate::Env).
    InvalidIdentifier(IdentifierError),
    /// A value of the wrong type, as in `1 + [2]` or `len(5)`.
    Type(Message),
    /// An argument of the right type but an unacceptable value, such as a negative count.
    InvalidArgument(Message),
    /// An operation that is not defined for its operands, such as indexing an integer.
    InvalidOperation(Message),
    /// A function received the wrong number of arguments. For methods, the counts include
    /// the receiver. `function` is empty when the evaluation forbids allocations.
    Arity {
        function: String,
        expected: ArgumentCount,
        actual: usize,
    },
    /// A failed computation on numbers: division by zero, overflow, or a value outside a
    /// function's domain.
    Arithmetic(ArithmeticError),
    /// A name, member, key or index that designates nothing.
    Lookup(LookupError),
    /// A string without a numeric reading.
    Conversion(ConversionError),
    /// A resource limit of the engine was reached, or an allocation was forbidden.
    Limit(LimitError),
    /// An object could not take part in an operation.
    Obj(ObjError),
    /// A type or built-in that the engine does not know, or cannot register.
    Registry(RegistryError),
    /// An error raised by the formula's `error` built-in.
    User(Message),
    /// Wraps another error with where it happened ("in function foo", "in argument 2",
    /// ...). [`Error::without_context`] strips these layers.
    Context {
        message: String,
        source: Box<Error>,
    },
    /// Any other failure, with its message.
    Misc {
        message: String,
    },
    /// An error raised by the host's own code, such as a Python exception from a function
    /// the host registered. Kept as is, so the host recovers it with
    /// [`HostError::downcast_ref`] once the evaluation fails.
    Host(HostError),
}

/// A variable name that is not a valid identifier (see [`is_identifier`](crate::is_identifier)),
/// returned by the methods of [`Env`](crate::Env) that bind names.
#[derive(Debug, Clone, PartialEq)]
pub struct IdentifierError {
    /// The rejected name.
    pub name: Arc<str>,
}

impl fmt::Display for IdentifierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Invalid identifier: `{}`", self.name)
    }
}

impl StdError for IdentifierError {}

/// A failed computation on numbers. Each variant holds a message describing the operands.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ArithmeticError {
    /// Division or remainder by zero.
    DivisionByZero(Message),
    /// An integer result outside the `i64` range, or a float without a representation.
    Overflow(Message),
    /// A math function outside its domain, such as `sqrt(-1)` or `ln(0)`.
    NumericDomain(Message),
}

impl fmt::Display for ArithmeticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DivisionByZero(message) | Self::Overflow(message) | Self::NumericDomain(message) => {
                f.write_str(message)
            }
        }
    }
}

impl StdError for ArithmeticError {}

/// A name, member, key or index that designates nothing.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum LookupError {
    /// A name with no binding. `available` lists the visible names, to help spot typos; it is
    /// empty when the evaluation forbids allocations.
    UnknownVariable {
        name: Arc<str>,
        available: String,
    },
    /// `value.member` where the value has no such member and its type no such method.
    /// `value` describes the value: its rendering, or only its type when the evaluation
    /// forbids allocations.
    UnknownMember {
        member: Index,
        value: Message,
    },
    /// A dictionary lookup `dict[key]` for a key that is absent. `key` is the key's
    /// rendering, or empty when the evaluation forbids allocations.
    UnknownKey {
        key: Message,
    },
    /// An index outside a list or string. `i128` holds both signed formula indexes and
    /// native `usize` indexes.
    IndexOutOfBounds {
        index: i128,
        length: usize,
    },
    /// A path, `a::b` or `::a`, that names no global and no type. `rooted` when written with a
    /// leading `::`.
    UnknownPath {
        path: Namespace,
        rooted: bool,
    },
    /// A path `a::b` whose first segment is a free binding, such as a local one, which
    /// shadows the namespace. Writing `::a::b` reaches the namespace.
    ShadowedNamespace {
        path: Namespace,
    },
}

impl fmt::Display for LookupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownVariable { name, available } if available.is_empty() => write!(
                f,
                "Unknown name `{name}`: no variable with this name is visible"
            ),
            Self::UnknownVariable { name, available } => write!(
                f,
                "Unknown name `{name}`: no variable with this name is visible. Available names: {available}"
            ),
            Self::UnknownMember { member, value } if value.is_empty() => write!(
                f,
                "Unknown member `{member}`: no stored value or method with this name exists"
            ),
            Self::UnknownMember { member, value } => write!(
                f,
                "Unknown member `{member}` on {value}: no stored value or method with this name exists"
            ),
            Self::UnknownKey { key } if key.is_empty() => write!(f, "Unknown dictionary key"),
            Self::UnknownKey { key } => write!(f, "Unknown dictionary key: {key}"),
            Self::IndexOutOfBounds { index, length: 0 } => {
                write!(f, "Index {index} out of bounds: the sequence is empty")
            }
            Self::IndexOutOfBounds { index, length } => write!(
                f,
                "Index {index} out of bounds: the sequence contains {length} element(s), so valid indexes range from {} to {}",
                -(*length as i128),
                length - 1
            ),
            Self::UnknownPath { path, rooted } => write!(
                f,
                "Unknown path `{}{}`: no global or type has this path",
                if *rooted { "::" } else { "" },
                PathDisplay(path)
            ),
            Self::ShadowedNamespace { path } => write!(
                f,
                "The variable `{}` shadows the namespace of `{}`: write `::{}` to reach the namespace",
                path[0],
                PathDisplay(path),
                PathDisplay(path)
            ),
        }
    }
}

impl StdError for LookupError {}

/// A string without a numeric reading, as in `int('abc')`. `value` describes the string;
/// it is empty when the evaluation forbids allocations.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ConversionError {
    /// The string is not an integer.
    InvalidInteger {
        value: Message,
        source: ParseIntError,
    },
    /// The string is not a number.
    InvalidFloat {
        value: Message,
        source: ParseFloatError,
    },
    /// The integer is not a Unicode scalar value, or the string does not hold exactly one
    /// character.
    InvalidChar {
        value: Message,
    },
}

impl fmt::Display for ConversionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInteger { value, .. } => write!(
                f,
                "Cannot convert {value} to an integer: the string is not a valid integer representation"
            ),
            Self::InvalidFloat { value, .. } => write!(
                f,
                "Cannot convert {value} to a number: the string is not a valid numeric representation"
            ),
            Self::InvalidChar { value } => write!(
                f,
                "Cannot convert {value} to a character: it must be a Unicode scalar value or a string of one character"
            ),
        }
    }
}

impl StdError for ConversionError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::InvalidInteger { source, .. } => Some(source),
            Self::InvalidFloat { source, .. } => Some(source),
            Self::InvalidChar { .. } => None,
        }
    }
}

/// A resource limit of the engine was reached, or an allocation was forbidden. Returned by
/// the engine's charging methods, such as [`Engine::charge_alloc`](crate::Engine::charge_alloc).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum LimitError {
    /// The call depth exceeded the engine's limit (see [`Engine::with_max_rec`](crate::Engine::with_max_rec)).
    /// `call_chain` describes the innermost calls; it is empty when the evaluation forbids
    /// allocations.
    Recursion {
        limit: usize,
        call_chain: String,
    },
    /// An evaluation needed more memory than the engine's limit
    /// (see [`Engine::with_max_alloc`](crate::Engine::with_max_alloc)). Sizes are in bytes;
    /// `used` is live memory with the [`TrackingAllocator`](crate::TrackingAllocator)
    /// installed, cumulative otherwise.
    Memory {
        requested: usize,
        used: usize,
        limit: usize,
    },
    /// The system allocator refused an allocation within the memory limit, or any
    /// allocation with the limit disabled.
    AllocationFailed {
        requested: usize,
    },
    /// An evaluation took more steps than the engine's limit
    /// (see [`Engine::with_max_steps`](crate::Engine::with_max_steps)).
    Steps {
        limit: u64,
    },
    /// An allocation in an evaluation that forbids them (see
    /// [`Engine::with_allow_alloc`](crate::Engine::with_allow_alloc)). Holds a description of
    /// the operation, when one is available.
    ForbiddenAllocation(Option<&'static str>),
}

impl fmt::Display for LimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Recursion { limit, call_chain } if call_chain.is_empty() => {
                write!(f, "Maximum function call depth ({limit}) exceeded")
            }
            Self::Recursion { limit, call_chain } => {
                write!(f, "Maximum function call depth ({limit}) exceeded: {call_chain}")
            }
            Self::Memory { requested, used, limit } => write!(
                f,
                "Memory limit exceeded: this formula needs {requested} more byte(s) but has already used {used} of its {limit}-byte budget"
            ),
            Self::AllocationFailed { requested } => {
                write!(f, "Out of memory: the system refused to allocate {requested} byte(s)")
            }
            Self::Steps { limit } => write!(
                f,
                "Step limit exceeded: this formula took more than {limit} evaluation steps"
            ),
            Self::ForbiddenAllocation(None) => {
                write!(f, "Allocation attempted when allocations are forbidden by the engine")
            }
            Self::ForbiddenAllocation(Some(operation)) => write!(
                f,
                "Allocation attempted when allocations are forbidden by the engine: {operation}"
            ),
        }
    }
}

impl StdError for LimitError {}

/// An object could not take part in an operation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ObjError {
    /// A deserialized object used before it was restored. Evaluation restores the values it
    /// reads, so this means one reached it some other way.
    Unresolved(Message),
    /// An operator that the operands' types do not define. `right` is `None` for a unary
    /// operator. The default operator methods of [`TypeObj`](crate::TypeObj) return it,
    /// which lets the other operand's type try the operation.
    UnsupportedOperation {
        operator: &'static str,
        left: Message,
        right: Option<Message>,
    },
    /// [`Obj::cast`](crate::Obj::cast) to a type the object does not have.
    MismatchedCast {
        expected: &'static str,
        found: Message,
    },
    /// Two keys of a deserialized dictionary that became equal when restored.
    DuplicateKey {
        key: String,
    },
}

impl fmt::Display for ObjError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unresolved(message) => write!(f, "Unresolved object: {message}"),
            Self::UnsupportedOperation { operator, left, right: None } => {
                write!(f, "Unsupported operation: `{operator}` is not defined for {left}")
            }
            Self::UnsupportedOperation { operator, left, right: Some(right) } => {
                write!(f, "Unsupported operation: `{operator}` is not defined between {left} and {right}")
            }
            Self::MismatchedCast { expected, found } => {
                write!(f, "Cannot cast an object of type {found} to {expected}")
            }
            Self::DuplicateKey { key } => write!(
                f,
                "Duplicate dictionary key {key}: two stored keys became equal when restored"
            ),
        }
    }
}

impl StdError for ObjError {}

/// A type or built-in the engine does not know, or a type it cannot register.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum RegistryError {
    /// An object type the engine has not registered, by path.
    UnregisteredType(Namespace),
    /// A deserialized built-in ([`Function::Deferred`](crate::Function::Deferred)) whose name
    /// matches no built-in of the engine: no global of `namespace` when `ty` is `None`, no
    /// method of `ty` otherwise.
    MissingBuiltin {
        namespace: Namespace,
        name: Arc<str>,
        ty: Option<Type>,
        reason: &'static str,
    },
    /// A type registered twice under the same path.
    DuplicateType(Namespace),
    /// A type name that is not a valid identifier, or that the language reserves (a keyword
    /// or a built-in type name).
    ReservedName(Arc<str>),
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnregisteredType(path) => write!(f, "Unknown object type `{}`: the engine has not registered it", PathDisplay(path)),
            Self::MissingBuiltin { namespace, name, ty, reason } => write!(f, "Missing builtin `{}`: {reason}", BuiltinName(namespace, ty.as_ref(), name)),
            Self::DuplicateType(path) => write!(f, "The object type `{}` is already registered", PathDisplay(path)),
            Self::ReservedName(name) => write!(
                f,
                "Cannot register an object type named `{name}`: the name is reserved or not a valid identifier"
            ),
        }
    }
}

impl StdError for RegistryError {}

macro_rules! from_group {
    ($($group:ident => $variant:ident),* $(,)?) => {
        $(
            impl From<$group> for Error {
                fn from(error: $group) -> Self {
                    Self::$variant(error)
                }
            }
        )*
    };
}

from_group!(
    IdentifierError => InvalidIdentifier,
    ArithmeticError => Arithmetic,
    LookupError => Lookup,
    ConversionError => Conversion,
    LimitError => Limit,
    ObjError => Obj,
    RegistryError => Registry,
);

/// A host error carried through an evaluation. Cloning shares it.
///
/// Two host errors are equal when they are the same error object.
#[derive(Clone, Debug)]
pub struct HostError(Arc<dyn StdError + Send + Sync>);

impl HostError {
    /// Wraps a host error.
    pub fn new(error: impl StdError + Send + Sync + 'static) -> Self {
        Self(Arc::new(error))
    }

    /// The wrapped error.
    pub fn get(&self) -> &(dyn StdError + Send + Sync + 'static) {
        self.0.as_ref()
    }

    /// The wrapped error, if it has type `T`.
    pub fn downcast_ref<T: StdError + 'static>(&self) -> Option<&T> {
        self.0.downcast_ref::<T>()
    }
}

impl PartialEq for HostError {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl Error {
    /// [`LimitError::ForbiddenAllocation`] for `operation`.
    pub fn forbidden_allocation(operation: &'static str) -> Self {
        Self::Limit(LimitError::ForbiddenAllocation(Some(operation)))
    }

    /// The error of `value.member` for a member the value lacks. Describes the value by its
    /// rendering, or by its type alone when the evaluation forbids allocations.
    pub(crate) fn unknown_member(member: &Index, value: &Value) -> Self {
        let value = if alloc_forbidden() { value.type_message() } else { Message::Owned(value.diagnostic()) };
        Self::Lookup(LookupError::UnknownMember { member: member.clone(), value })
    }

    /// The error of `dict[key]` for an absent key.
    pub(crate) fn unknown_key(key: &Value) -> Self {
        let key = if alloc_forbidden() { Message::Static("") } else { Message::Owned(key.diagnostic()) };
        Self::Lookup(LookupError::UnknownKey { key })
    }

    /// Returns `true` when the underlying error is [`LookupError::UnknownMember`](crate::LookupError::UnknownMember): the value
    /// has no member of that name, as opposed to a member that failed.
    pub fn is_unknown_member(&self) -> bool {
        matches!(self.without_context(), Self::Lookup(LookupError::UnknownMember { .. }))
    }

    /// Returns `true` when the underlying error is [`ObjError::UnsupportedOperation`]: the
    /// operand's type does not define the operator, so the other operand may.
    pub fn is_unsupported_operation(&self) -> bool {
        matches!(self.without_context(), Self::Obj(ObjError::UnsupportedOperation { .. }))
    }

    /// Wraps the error in [`Error::Context`] with `message`.
    ///
    /// During an evaluation that forbids allocations, the error is returned unchanged: the
    /// context needs a boxed copy of the error and an owned message.
    pub fn context(self, message: impl Into<String>) -> Self {
        if alloc_forbidden() {
            return self;
        }
        Self::Context {
            message: message.into(),
            source: Box::new(self),
        }
    }

    /// Returns the underlying error, beneath every [`Error::Context`] layer.
    pub fn without_context(&self) -> &Self {
        let mut error = self;
        while let Self::Context { source, .. } = error {
            error = source;
        }
        error
    }

    /// Iterates over this error and all its sources, outermost first.
    pub fn chain(&self) -> impl Iterator<Item = &(dyn StdError + 'static)> {
        let mut next: Option<&(dyn StdError + 'static)> = Some(self);
        std::iter::from_fn(move || {
            let error = next?;
            next = error.source();
            Some(error)
        })
    }

    /// The name of the underlying error, as [`to_dict`](Self::to_dict) gives it in `kind`: the
    /// variant's name, or for a grouped error the name of its inner variant (`"DivisionByZero"`,
    /// `"StepLimit"`).
    pub fn kind(&self) -> &'static str {
        match self.without_context() {
            Error::Lexical { .. } => "Lexical",
            Error::Syntax { .. } => "Syntax",
            Error::UnclosedFormula => "UnclosedFormula",
            Error::InvalidJoker => "InvalidJoker",
            Error::InvalidIdentifier(_) => "InvalidIdentifier",
            Error::Type(_) => "Type",
            Error::InvalidArgument(_) => "InvalidArgument",
            Error::InvalidOperation(_) => "InvalidOperation",
            Error::Arity { .. } => "Arity",
            Error::Arithmetic(ArithmeticError::DivisionByZero(_)) => "DivisionByZero",
            Error::Arithmetic(ArithmeticError::Overflow(_)) => "Overflow",
            Error::Arithmetic(ArithmeticError::NumericDomain(_)) => "NumericDomain",
            Error::Lookup(LookupError::UnknownVariable { .. }) => "UnknownVariable",
            Error::Lookup(LookupError::UnknownMember { .. }) => "UnknownMember",
            Error::Lookup(LookupError::UnknownKey { .. }) => "UnknownKey",
            Error::Lookup(LookupError::IndexOutOfBounds { .. }) => "IndexOutOfBounds",
            Error::Lookup(LookupError::UnknownPath { .. }) => "UnknownPath",
            Error::Lookup(LookupError::ShadowedNamespace { .. }) => "ShadowedNamespace",
            Error::Conversion(ConversionError::InvalidInteger { .. }) => "InvalidInteger",
            Error::Conversion(ConversionError::InvalidFloat { .. }) => "InvalidFloat",
            Error::Conversion(ConversionError::InvalidChar { .. }) => "InvalidChar",
            Error::Limit(LimitError::Recursion { .. }) => "RecursionLimit",
            Error::Limit(LimitError::Memory { .. }) => "AllocationLimit",
            Error::Limit(LimitError::AllocationFailed { .. }) => "AllocationFailed",
            Error::Limit(LimitError::Steps { .. }) => "StepLimit",
            Error::Limit(LimitError::ForbiddenAllocation(_)) => "ForbiddenAllocation",
            Error::Obj(ObjError::Unresolved(_)) => "UnresolvedObj",
            Error::Obj(ObjError::UnsupportedOperation { .. }) => "UnsupportedOperation",
            Error::Obj(ObjError::MismatchedCast { .. }) => "MismatchedCast",
            Error::Obj(ObjError::DuplicateKey { .. }) => "DuplicateKey",
            Error::Registry(RegistryError::UnregisteredType(_)) => "UnregisteredObjType",
            Error::Registry(RegistryError::MissingBuiltin { .. }) => "MissingBuiltin",
            Error::Registry(RegistryError::DuplicateType(_)) => "DuplicateType",
            Error::Registry(RegistryError::ReservedName(_)) => "ReservedTypeName",
            Error::User(_) => "User",
            Error::Context { .. } => "Context",
            Error::Misc { .. } => "Misc",
            Error::Host(_) => "Host",
        }
    }

    /// The group of the underlying error, as [`to_dict`](Self::to_dict) gives it in `group`:
    /// `"Arithmetic"`, `"Lookup"`, `"Conversion"`, `"Limit"`, `"Obj"` or `"Registry"`, or
    /// `None` for an ungrouped error.
    pub fn group(&self) -> Option<&'static str> {
        match self.without_context() {
            Error::Arithmetic(_) => Some("Arithmetic"),
            Error::Lookup(_) => Some("Lookup"),
            Error::Conversion(_) => Some("Conversion"),
            Error::Limit(_) => Some("Limit"),
            Error::Obj(_) => Some("Obj"),
            Error::Registry(_) => Some("Registry"),
            _ => None,
        }
    }

    /// The error as a formula dictionary, as the handler of `try(f, handler)` receives it:
    ///
    /// ```text
    /// {kind: "IndexOutOfBounds", group: "Lookup", msg: "Index 5 out of bounds: ...", data: {index: 5, length: 3}}
    /// ```
    ///
    /// `kind` is [`kind`](Self::kind), `group` is [`group`](Self::group) (or `null`), `msg` is
    /// the full message with context, and `data` holds the variant's fields. Lexical and
    /// syntax errors nest their own `{kind, data}` under `data.source`.
    pub fn to_dict(&self) -> Value {
        let source = self.without_context();
        let mut data = IndexMap::new();
        let mut put = |name: &str, value: Value| {
            data.insert(Key(name.into()), value);
        };
        let text = |text: &str| Value::String(text.into());
        match source {
            Error::Lexical { position, kind } => {
                put("position", Value::Int(*position as i64));
                put("source", kind.to_dict());
            }
            Error::Syntax { token_index, kind } => {
                put("index", Value::Int(*token_index as i64));
                put("source", kind.to_dict());
            }
            Error::InvalidIdentifier(IdentifierError { name }) => put("value", Value::String(name.clone())),
            Error::InvalidOperation(message) => put("message", message.clone().into()),
            Error::Arity { function, expected, actual } => {
                put("function", text(function));
                put("expected", expected.to_dict());
                put("actual", Value::Int(*actual as i64));
            }
            Error::Lookup(LookupError::UnknownVariable { name, .. }) => put("name", Value::String(name.clone())),
            Error::Lookup(LookupError::UnknownMember { member, value }) => {
                put("member", member.clone().into());
                put("value", value.clone().into());
            }
            Error::Lookup(LookupError::UnknownKey { key }) => put("key", key.clone().into()),
            Error::Lookup(LookupError::IndexOutOfBounds { index, length }) => {
                put("index", Value::Int(*index as i64));
                put("length", Value::Int(*length as i64));
            }
            Error::Lookup(LookupError::UnknownPath { path, .. } | LookupError::ShadowedNamespace { path }) => {
                put("path", text(&PathDisplay(path).to_string()))
            }
            Error::Conversion(ConversionError::InvalidInteger { value, .. } | ConversionError::InvalidFloat { value, .. } | ConversionError::InvalidChar { value }) => {
                put("value", value.clone().into())
            }
            Error::Limit(LimitError::Recursion { limit, .. }) => put("limit", Value::Int(*limit as i64)),
            Error::Limit(LimitError::Memory { requested, used, limit }) => {
                put("requested", Value::Int(*requested as i64));
                put("used", Value::Int(*used as i64));
                put("limit", Value::Int(*limit as i64));
            }
            Error::Limit(LimitError::AllocationFailed { requested }) => put("requested", Value::Int(*requested as i64)),
            // Saturate: a limit above i64::MAX is effectively unlimited anyway.
            Error::Limit(LimitError::Steps { limit }) => put("limit", Value::Int(i64::try_from(*limit).unwrap_or(i64::MAX))),
            Error::Limit(LimitError::ForbiddenAllocation(Some(operation))) => put("message", text(operation)),
            Error::Obj(ObjError::Unresolved(message)) => put("message", message.clone().into()),
            Error::Obj(ObjError::UnsupportedOperation { operator, left, right }) => {
                put("operator", text(operator));
                put("left", left.clone().into());
                put("right", right.clone().map_or(Value::Null, Value::from));
            }
            Error::Obj(ObjError::MismatchedCast { expected, found }) => {
                put("expected", text(expected));
                put("found", found.clone().into());
            }
            Error::Obj(ObjError::DuplicateKey { key }) => put("key", text(key)),
            Error::Registry(RegistryError::UnregisteredType(path) | RegistryError::DuplicateType(path)) => {
                put("name", text(&PathDisplay(path).to_string()))
            }
            Error::Registry(RegistryError::ReservedName(name)) => put("name", Value::String(name.clone())),
            Error::Registry(RegistryError::MissingBuiltin { namespace, name, ty, reason }) => {
                put("namespace", text(&PathDisplay(namespace).to_string()));
                put("name", Value::String(name.clone()));
                put("type", ty.clone().map_or(Value::Null, Value::Type));
                put("message", text(reason));
            }
            Error::Context { source, .. } => put("source", source.to_dict()),
            Error::Misc { message } => put("message", text(message)),
            Error::Host(error) => put("message", text(&error.to_string())),
            _ => {}
        }
        let mut dict = IndexMap::new();
        dict.insert(Key("kind".into()), text(self.kind()));
        dict.insert(Key("group".into()), self.group().map_or(Value::Null, text));
        dict.insert(Key("msg".into()), Value::String(self.to_string().into()));
        dict.insert(Key("data".into()), Value::dict(data.into()));
        Value::dict(dict.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lexical { position, kind } => write!(f, "{kind} (character {position})")?,
            Self::Syntax { token_index, kind } => write!(f, "{kind} (token {token_index})")?,
            Self::UnclosedFormula => write!(f, "Unclosed spliced formula: missing closing `}}`")?,
            Self::InvalidJoker => write!(f, "Invalid use of joker")?,
            Self::InvalidIdentifier(error) => write!(f, "{error}")?,
            Self::Type(message) | Self::InvalidArgument(message) | Self::User(message) => f.write_str(message)?,
            Self::InvalidOperation(message) => write!(f, "Invalid operation: {message}")?,
            Self::Arity { function, expected, actual } if function.is_empty() => write!(
                f,
                "The function requires {expected} argument(s), but {actual} were provided"
            )?,
            Self::Arity { function, expected, actual } => write!(
                f,
                "{function} requires {expected} argument(s), but {actual} were provided"
            )?,
            Self::Arithmetic(error) => write!(f, "{error}")?,
            Self::Lookup(error) => write!(f, "{error}")?,
            Self::Conversion(error) => write!(f, "{error}")?,
            Self::Limit(error) => write!(f, "{error}")?,
            Self::Obj(error) => write!(f, "{error}")?,
            Self::Registry(error) => write!(f, "{error}")?,
            Self::Context { message, .. } => f.write_str(message)?,
            Self::Misc { message } => write!(f, "Error: {message}")?,
            // The host error is shown here rather than listed as a `source`, so that the
            // alternate format does not print it twice.
            Self::Host(error) => write!(f, "{error}")?,
        }
        if f.alternate() {
            if let Some(source) = self.source() {
                write!(f, ": {source:#}")?;
            }
        }
        Ok(())
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Context { source, .. } => Some(source.as_ref()),
            Self::Lexical { kind, .. } => kind.source(),
            Self::Conversion(error) => error.source(),
            _ => None,
        }
    }
}

/// Attaches context to an error result.
pub(crate) trait ResultContext<T> {
    /// Wraps the error, if any, in [`Error::Context`] with `message`.
    fn context(self, message: impl Into<String>) -> Result<T>;
    /// Like `context`, building the message only when there is an error.
    fn with_context(self, message: impl FnOnce() -> String) -> Result<T>;
}

impl<T> ResultContext<T> for Result<T> {
    fn context(self, message: impl Into<String>) -> Result<T> {
        self.map_err(|error| error.context(message))
    }

    fn with_context(self, message: impl FnOnce() -> String) -> Result<T> {
        self.map_err(|error| {
            if alloc_forbidden() {
                error
            } else {
                error.context(message())
            }
        })
    }
}

// Every call site must select a concrete error variant; there is no untyped fallback.
//
// During an evaluation that forbids allocations the message is the format string itself,
// placeholders included ("Cannot add {} and {}"): it is `'static`, so nothing is allocated,
// and it still says what went wrong. The arguments are not evaluated in that case.
macro_rules! error {
    ($group:ident :: $variant:ident, $template:literal $($arg:tt)*) => {
        $crate::err::Error::from(if $crate::err::alloc_forbidden() {
            $crate::err::$group::$variant($crate::err::Message::Static($template))
        } else {
            $crate::err::$group::$variant($crate::err::Message::Owned(format!($template $($arg)*)))
        })
    };
    ($variant:ident, $template:literal $($arg:tt)*) => {
        if $crate::err::alloc_forbidden() {
            $crate::err::Error::$variant($crate::err::Message::Static($template))
        } else {
            $crate::err::Error::$variant($crate::err::Message::Owned(format!($template $($arg)*)))
        }
    };
}

macro_rules! bail {
    ($group:ident :: $variant:ident, $($arg:tt)*) => {
        return Err($crate::err::error!($group::$variant, $($arg)*))
    };
    ($variant:ident, $($arg:tt)*) => {
        return Err($crate::err::error!($variant, $($arg)*))
    };
}

use crate::{Namespace, PathDisplay, expr::Index, func::BuiltinName, parser::Token, values::{Dict, Key, Type, Value}};

pub(crate) use {bail, error};
