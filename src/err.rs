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
        match message {
            Message::Static(message) => Self::String(message.into()),
            Message::Owned(message) => Self::String(message.into()),
            Message::Shared(message) => Self::String(message.clone()),
        }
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
    /// A backslash at the very end of the source, inside a string.
    IncompleteEscape,
    /// A string whose closing quote is missing.
    UnterminatedString,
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
            Self::ExpectedIdentifier => "ExpectedIdentifier",
            Self::InvalidUnicodeEscape { .. } => "InvalidUnicodeEscape",
        };
        dict.insert(Key("kind".into()), Value::String(kind.into()));
        dict.insert(Key("data".into()), Value::Dict(Arc::new(data)));
        Value::Dict(Arc::new(dict))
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
        dict.insert(Key("data".into()), Value::Dict(Arc::new(data)));
        Value::Dict(Arc::new(dict))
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
        dict.insert(Key("data".into()), Value::Dict(Arc::new(data)));
        Value::Dict(Arc::new(dict))
    }
}

/// A formula failure. [`Error::Context`] layers keep the underlying variant; reach it
/// with [`Error::without_context`].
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
    /// An operation that is not allowed, such as adding a string to an integer.
    InvalidOperation {
        message: Message,
    },
    /// A value of the wrong type, as in `1 + [2]` or `len(5)`.
    Type(Message),
    /// Attempt to use or cast an unresolved object.
    UnresolvedObj(Message),
    /// An object type that has not been registered with the engine.
    UnregisteredObjType(Arc<str>),
    /// An attempt to cast a value to an incompatible type.
    MismatchedCast(Message),
    /// An argument of the right type but an unacceptable value, such as a negative count.
    InvalidArgument(Message),
    /// Integer division or remainder by zero. Float division by zero gives `inf` or NaN.
    DivisionByZero(Message),
    /// An integer result outside the `i64` range, or a float without a representation.
    Overflow(Message),
    /// A math function outside its domain, such as `sqrt(-1)` or `ln(0)`.
    NumericDomain(Message),
    /// A name with no binding. `available` lists the visible names, to help spot typos.
    UnknownVariable {
        name: Arc<str>,
        available: String,
    },
    /// `value.member` where the value has no such key and its type no such method. `value`
    /// is a short rendering of the value.
    UnknownMember {
        member: String,
        value: String,
    },
    /// A dictionary lookup `dict[key]` for a key that is absent.
    UnknownKey {
        key: String,
    },
    /// An index outside a list or string. `i128` holds both signed formula indexes and
    /// native `usize` indexes.
    IndexOutOfBounds {
        index: i128,
        length: usize,
    },
    /// A function received the wrong number of arguments. For methods, the counts include
    /// the receiver.
    Arity {
        function: String,
        expected: ArgumentCount,
        actual: usize,
    },
    /// The call depth exceeded the engine's limit (see [`Engine::with_max_rec`](crate::Engine::with_max_rec)).
    /// `call_chain` describes the innermost calls.
    RecursionLimit {
        limit: usize,
        call_chain: String,
    },
    /// An evaluation needed more memory than the engine's limit
    /// (see [`Engine::with_max_alloc`](crate::Engine::with_max_alloc)). Sizes are in bytes;
    /// `used` is live memory with the [`TrackingAllocator`](crate::TrackingAllocator) installed,
    /// cumulative otherwise.
    AllocationLimit {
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
    StepLimit {
        limit: u64,
    },
    /// A string without an integer reading, as in `int('abc')`.
    InvalidInteger {
        value: String,
        source: ParseIntError,
    },
    /// A string without a float reading, as in `float('abc')`.
    InvalidFloat {
        value: String,
        source: ParseFloatError,
    },
    /// The joker `_` outside a partial application, or as a `$_` substitution.
    InvalidJoker,
    /// A variable name that is not a valid identifier, given to an [`Env`](crate::Env).
    /// See [`is_identifier`](crate::is_identifier).
    InvalidIdentifier {
        value: String,
    },
    /// An unclosed formula in a format string, such as `${...` without its `}`.
    UnclosedFormula,
    /// An error raised by the formula's `error` built-in.
    User(Message),
    /// A deserialized built-in ([`Function::Deferred`](crate::Function::Deferred)) whose name
    /// matches no global built-in of the engine.
    MissingBuiltin {
        name: String,
        message: String,
    },
    /// An allocation in an evaluation that forbids them (see
    /// [`Engine::with_allow_alloc`](crate::Engine::with_allow_alloc)). Holds a description of
    /// the operation, when one is available.
    ForbiddenAllocation(Option<&'static str>),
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

    /// The error as a formula dictionary, as the handler of `try(f, handler)` receives it:
    ///
    /// ```text
    /// {kind: "IndexOutOfBounds", msg: "Index 5 out of bounds: ...", data: {index: 5, length: 3}}
    /// ```
    ///
    /// `kind` is the name of the innermost variant (context layers are skipped), `msg` is the
    /// full message with context, and `data` holds the variant's fields. Lexical and syntax
    /// errors nest their own `{kind, data}` under `data.source`.
    pub fn to_dict(&self) -> Value {
        let source = self.without_context();
        let mut dict = IndexMap::new();
        let mut data = IndexMap::new();
        let kind = match source {
            Error::Lexical { position, kind } => {
                data.insert(Key("position".into()), Value::Int(*position as i64));
                data.insert(Key("source".into()), kind.to_dict());
                "Lexical"
            },
            Error::Syntax { token_index, kind } => {
                data.insert(Key("index".into()), Value::Int(*token_index as i64));
                data.insert(Key("source".into()), kind.to_dict());

                "Syntax"
            },
            Error::Type(_) => {
                //data.insert("type".into(), EvalValue::String(tp.clone().into()));
                "Type"
            },
            Error::UnresolvedObj(message) => {
                data.insert(Key("message".into()), Value::String(message.clone().arc()));
                "UnresolvedObj"
            },
            Error::UnregisteredObjType(nm) => {
                data.insert(Key("name".into()), Value::String(nm.clone()));
                "UnregiteredObjType"
            }
            Error::MismatchedCast(message) => {
                data.insert(Key("message".into()), Value::String(message.clone().arc()));
                "MismatchedCast"
            }
            Error::InvalidArgument(_) => {
                //data.insert("arg".into(), EvalValue::String(arg.clone().into()));
                "InvalidArgument"
            },
            Error::InvalidOperation { message } => {
                data.insert(Key("message".into()), message.clone().into());
                "InvalidOperation"
            },
            Error::DivisionByZero(_) => {
                "DivisionByZero"
            },
            Error::Overflow(_) => {
                "Overflow"
            },
            Error::NumericDomain(_) => {
                "NumericDomain"
            },
            Error::User(_) => {
                "User"
            },
            Error::UnknownVariable { name, available: _ } => {
                data.insert(Key("name".into()), Value::String(name.clone()));
                "UnknownVariable"
            },
            Error::UnknownMember { member, value } => {
                data.insert(Key("member".into()), Value::String(member.clone().into()));
                data.insert(Key("value".into()), Value::String(value.clone().into()));
                "UnknownMember"
            },
            Error::UnknownKey { key } => {
                data.insert(Key("key".into()), Value::String(key.clone().into()));
                "UnknownKey"
            },
            Error::IndexOutOfBounds { index, length } => {
                data.insert(Key("index".into()), Value::Int(*index as i64));
                data.insert(Key("length".into()), Value::Int(*length as i64));
                "IndexOutOfBounds"
            },
            Error::Arity { function, expected, actual } => {
                data.insert(Key("function".into()), Value::String(function.clone().into()));
                data.insert(Key("expected".into()), expected.to_dict());
                data.insert(Key("actual".into()), Value::Int(*actual as i64));
                "Arity"
            },
            Error::RecursionLimit { limit, call_chain: _ } => {
                data.insert(Key("limit".into()), Value::Int(*limit as i64));
                // data.insert("call_chain".into(), EvalValue::Array(call_chain.iter().map(|s| EvalValue::String(s.clone().into())).collect()));
                "RecursionLimit"
            },
            Error::AllocationLimit { requested, used, limit } => {
                data.insert(Key("requested".into()), Value::Int(*requested as i64));
                data.insert(Key("used".into()), Value::Int(*used as i64));
                data.insert(Key("limit".into()), Value::Int(*limit as i64));
                "AllocationLimit"
            },
            Error::AllocationFailed { requested } => {
                data.insert(Key("requested".into()), Value::Int(*requested as i64));
                "AllocationFailed"
            },
            Error::StepLimit { limit } => {
                // Saturate: a limit above i64::MAX is effectively unlimited anyway.
                data.insert(Key("limit".into()), Value::Int(i64::try_from(*limit).unwrap_or(i64::MAX)));
                "StepLimit"
            },
            Error::InvalidInteger { value, source: _ } => {
                data.insert(Key("value".into()), Value::String(value.clone().into()));
                "InvalidInteger"
            },
            Error::InvalidFloat { value, source: _ } => {
                data.insert(Key("value".into()), Value::String(value.clone().into()));
                "InvalidFloat"
            },
            Error::InvalidJoker => {
                "InvalidJoker"
            },
            Error::InvalidIdentifier { value } => {
                data.insert(Key("value".into()), Value::String(value.clone().into()));
                "InvalidIdentifier"
            },
            Error::UnclosedFormula => {
                "UnclosedFormula"
            },
            Error::ForbiddenAllocation(msg) => {
                if let Some(msg) = msg {
                    data.insert(Key("message".into()), Value::String((*msg).into()));
                }
                "ForbiddenAllocation"
            },
            Error::MissingBuiltin { name, message } => {
                data.insert(Key("name".into()), Value::String(name.clone().into()));
                data.insert(Key("message".into()), Value::String(message.clone().into()));
                "MissingBuiltin"
            },
            Error::Context { message: _, source } => {
                data.insert(Key("source".into()), source.to_dict());
                "Context"
            },
            Error::Misc { message } => {
                data.insert(Key("message".into()), Value::String(message.clone().into()));
                "Misc"
            }
            Error::Host(error) => {
                data.insert(Key("message".into()), Value::String(error.to_string().into()));
                "Host"
            }
        };
        dict.insert(Key("kind".into()), Value::String(kind.into()));
        dict.insert(Key("msg".into()), Value::String(self.to_string().into()));
        dict.insert(Key("data".into()), Value::Dict(Arc::from(data)));
        Value::Dict(Arc::from(dict))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lexical { position, kind } => write!(f, "{kind} (character {position})")?,
            Self::Syntax { token_index, kind } => write!(f, "{kind} (token {token_index})")?,
            Self::Type(message)
            | Self::InvalidArgument(message)
            | Self::DivisionByZero(message)
            | Self::Overflow(message)
            | Self::NumericDomain(message)
            | Self::User(message) => f.write_str(message)?,
            Self::UnknownVariable { name, available } if available.is_empty() => write!(
                f,
                "Unknown name `{name}`: no variable with this name is visible"
            )?,
            Self::UnknownVariable { name, available } => write!(
                f,
                "Unknown name `{name}`: no variable with this name is visible. Available names: {available}"
            )?,
            Self::UnknownMember { member, value } if member.is_empty() && value.is_empty() => write!(
                f,
                "Unknown member: no stored value or method with this name exists"
            )?,
            Self::UnknownMember { member, value } => write!(
                f,
                "Unknown member {member} on {value}: no stored value or method with this name exists"
            )?,
            Self::UnknownKey { key } => write!(f, "Unknown dictionary key: {key}")?,
            Self::InvalidOperation { message } => write!(f, "Invalid operation: {message}")?,
            Self::IndexOutOfBounds { index, length: 0 } => {
                write!(f, "Index {index} out of bounds: the sequence is empty")?
            }
            Self::IndexOutOfBounds { index, length } => write!(
                f,
                "Index {index} out of bounds: the sequence contains {length} element(s), so valid indexes range from {} to {}",
                -(*length as i128),
                length - 1
            )?,
            Self::Arity {
                function,
                expected,
                actual,
            } if function.is_empty() => write!(
                f,
                "The function requires {expected} argument(s), but {actual} were provided"
            )?,
            Self::Arity {
                function,
                expected,
                actual,
            } => write!(
                f,
                "{function} requires {expected} argument(s), but {actual} were provided"
            )?,
            Self::RecursionLimit { limit, call_chain } if call_chain.is_empty() => write!(
                f,
                "Maximum function call depth ({limit}) exceeded"
            )?,
            Self::RecursionLimit { limit, call_chain } => write!(
                f,
                "Maximum function call depth ({limit}) exceeded: {call_chain}"
            )?,
            Self::AllocationLimit { requested, used, limit } => write!(
                f,
                "Memory limit exceeded: this formula needs {requested} more byte(s) but has already used {used} of its {limit}-byte budget"
            )?,
            Self::AllocationFailed { requested } => write!(
                f,
                "Out of memory: the system refused to allocate {requested} byte(s)"
            )?,
            Self::StepLimit { limit } => write!(
                f,
                "Step limit exceeded: this formula took more than {limit} evaluation steps"
            )?,
            Self::InvalidInteger { value, .. } => write!(
                f,
                "Cannot convert {value} to an integer: the string is not a valid integer representation"
            )?,
            Self::InvalidFloat { value, .. } => write!(
                f,
                "Cannot convert {value} to a number: the string is not a valid numeric representation"
            )?,
            Self::InvalidJoker => write!(
                f,
                "Invalid use of joker"
            )?,
            Self::InvalidIdentifier { value } => write!(
                f,
                "Invalid identifier: `{value}`"
            )?,
            Self::UnclosedFormula => write!(
                f,
                "Unclosed spliced formula: missing closing `}}`"
            )?,
            Self::UnresolvedObj(message) => write!(
                f,
                "Attempted to use or cast an unresolved object: {message}"
            )?,
            Self::UnregisteredObjType(name) => write!(
                f,
                "Attempted to resolve an unregistered object type: {name}"
            )?,
            Self::MismatchedCast(message) => write!(
                f,
                "Attempted to cast a value to an incompatible type: {message}"
            )?,
            Self::MissingBuiltin { name, message } => write!(
                f,
                "Missing builtin `{name}`: {message}"
            )?,
            Self::ForbiddenAllocation(msg) => write!(
                f,
                "Allocation attempted when allocations are forbidden by the engine{}",
                msg.map_or("".into(), |m| format!(": {m}"))
            )?,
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
            Self::InvalidInteger { source, .. } => Some(source),
            Self::InvalidFloat { source, .. } => Some(source),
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
    ($variant:ident, $template:literal $($arg:tt)*) => {
        if $crate::err::alloc_forbidden() {
            $crate::err::Error::$variant($crate::err::Message::Static($template))
        } else {
            $crate::err::Error::$variant($crate::err::Message::Owned(format!($template $($arg)*)))
        }
    };
}

macro_rules! bail {
    ($variant:ident, $($arg:tt)*) => {
        return Err($crate::err::error!($variant, $($arg)*))
    };
}

use crate::{parser::Token, values::{Key, Value}};

pub(crate) use {bail, error};
