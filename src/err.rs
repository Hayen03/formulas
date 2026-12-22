//! Typed formula errors and their diagnostic context.
//!
//! Match on [`Error::without_context`] to handle a failure regardless of how many
//! formula or function calls it passed through. [`Error::chain`] and alternate
//! display (`format!("{error:#}")`) include the diagnostic context.
//!
//! ```
//! use formulas::{parse_next, Error};
//! use formulas::err::SyntaxError;
//!
//! let error = parse_next("1 +").unwrap_err();
//! assert!(matches!(error.without_context(), Error::Syntax {
//!     kind: SyntaxError::ExpectedExpression { .. }, ..
//! }));
//! ```

use indexmap::IndexMap;

use crate::{EvalKey, EvalValue, Token};
use std::{
    borrow::Cow, cell::Cell, error::Error as StdError, fmt, num::{ParseFloatError, ParseIntError}, sync::Arc,
};

/// A diagnostic message. Building one from a fixed message or from a string the formula
/// already holds never allocates; only formatted messages are owned.
///
/// It dereferences to `str` and compares with `&str`, so it reads like a string.
#[derive(Clone)]
pub enum Message {
    /// A fixed message, or a format string left unformatted because the evaluation forbids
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

/// The result type used by formula parsing, evaluation, and builtin functions.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A failure to tokenize the source. Positions count Unicode scalar values.
#[derive(Debug, Clone, PartialEq)]
pub enum LexError {
    /// A character that starts no token, such as `@` or `#`.
    UnexpectedCharacter(char),
    /// A single `?`. The only operator using it is the null-coalescing `??`.
    LoneQuestionMark,
    /// A radix prefix (`0x`, `0o`, `0b`) with no digits after it.
    MissingDigits {
        radix: u32,
    },
    /// A digit that does not belong to the literal's base, as in `0b102`.
    InvalidDigit {
        radix: u32,
    },
    /// An integer literal that does not fit in an `i64`. `literal` is the source text.
    InvalidInteger {
        literal: String,
        source: ParseIntError,
    },
    /// A float literal that Rust's parser refuses. `literal` is the source text.
    InvalidFloat {
        literal: String,
        source: ParseFloatError,
    },
    /// A backslash at the very end of the source, inside a string.
    IncompleteEscape,
    /// A string whose closing quote is missing.
    UnterminatedString,
    /// A place that needs a name (for example after `$` or a `.`) holds none.
    ExpectedIdentifier,
    /// A malformed `\u{...}` escape: bad hex digits (`source` is the parse error) or a code
    /// point that is not a Unicode scalar value (`source` is `None`).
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
    pub fn to_dict(&self) -> EvalValue {
        let mut dict = IndexMap::new();
        let mut data = IndexMap::new();
        let kind = match self {
            Self::UnexpectedCharacter(c) => {
                data.insert(EvalKey("character".into()), EvalValue::String(c.to_string().into()));
                "UnexpectedCharacter"
            },
            Self::LoneQuestionMark => "LoneQuestionMark",
            Self::MissingDigits { radix } => {
                data.insert(EvalKey("radix".into()), EvalValue::Int(*radix as i64));
                "MissingDigits"
            },
            Self::InvalidDigit { radix } => {
                data.insert(EvalKey("radix".into()), EvalValue::Int(*radix as i64));
                "InvalidDigit"
            },
            Self::InvalidInteger { literal, .. } => {
                data.insert(EvalKey("literal".into()), EvalValue::String(literal.clone().into()));
                "InvalidInteger"
            },
            Self::InvalidFloat { literal, .. } => {
                data.insert(EvalKey("literal".into()), EvalValue::String(literal.clone().into()));
                "InvalidFloat"
            },
            Self::IncompleteEscape => "IncompleteEscape",
            Self::UnterminatedString => "UnterminatedString",
            Self::ExpectedIdentifier => "ExpectedIdentifier",
            Self::InvalidUnicodeEscape { .. } => "InvalidUnicodeEscape",
        };
        dict.insert(EvalKey("kind".into()), EvalValue::String(kind.into()));
        dict.insert(EvalKey("data".into()), EvalValue::Object(Arc::new(data)));
        EvalValue::Object(Arc::new(dict))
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
    /// The token after `.` is neither a name nor an integer index.
    ExpectedProperty { found: Token },
    /// A binding uses a reserved word or an otherwise invalid name.
    InvalidBinding { name: String },
    /// The same name is bound twice in one set of patterns, as in `fn x, x -> x`.
    DuplicateBinding { name: String },
    /// A list pattern has more than one rest capture (`...rest`).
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
    pub fn to_dict(&self) -> EvalValue {
        let mut dict = IndexMap::new();
        let mut data = IndexMap::new();
        let kind = match self {
            Self::TrailingToken { found } => {
                data.insert(EvalKey("found".into()), EvalValue::String(found.to_string().into()));
                "TrailingToken"
            },
            Self::ExpectedExpression { found } => {
                data.insert(EvalKey("found".into()), EvalValue::String(found.to_string().into()));
                "ExpectedExpression"
            },
            Self::ExpectedToken { expected, found } => {
                data.insert(EvalKey("expected".into()), EvalValue::String(expected.to_string().into()));
                data.insert(EvalKey("found".into()), EvalValue::String(found.to_string().into()));
                "ExpectedToken"
            },
            Self::ExpectedKeyword { expected, found } => {
                data.insert(EvalKey("expected".into()), EvalValue::String(expected.clone().into()));
                data.insert(EvalKey("found".into()), EvalValue::String(found.to_string().into()));
                "ExpectedKeyword"
            },
            Self::ExpectedBinding { found } => {
                data.insert(EvalKey("found".into()), EvalValue::String(found.to_string().into()));
                "ExpectedBinding"
            },
            Self::ExpectedProperty { found } => {
                data.insert(EvalKey("found".into()), EvalValue::String(found.to_string().into()));
                "ExpectedProperty"
            },
            Self::InvalidBinding { name } => {
                data.insert(EvalKey("name".into()), EvalValue::String(name.clone().into()));
                "InvalidBinding"
            },
            Self::DuplicateBinding { name } => {
                data.insert(EvalKey("name".into()), EvalValue::String(name.clone().into()));
                "DuplicateBinding"
            },
            Self::MultipleRestPatterns => "MultipleRestPatterns",
        };
        dict.insert(EvalKey("kind".into()), EvalValue::String(kind.into()));
        dict.insert(EvalKey("data".into()), EvalValue::Object(Arc::new(data)));
        EvalValue::Object(Arc::new(dict))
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
    pub fn to_dict(&self) -> EvalValue {
        let mut dict = IndexMap::new();
        let mut data = IndexMap::new();
        let kind = match self {
            Self::Exactly(count) => {
                data.insert(EvalKey("count".into()), EvalValue::Int(*count as i64));
                "Exactly"
            }
            Self::AtLeast(count) => {
                data.insert(EvalKey("count".into()), EvalValue::Int(*count as i64));
                "AtLeast"
            }
            Self::Between { min, max } => {
                data.insert(EvalKey("min".into()), EvalValue::Int(*min as i64));
                data.insert(EvalKey("max".into()), EvalValue::Int(*max as i64));
                "Between"
            }
        };
        dict.insert(EvalKey("kind".into()), EvalValue::String(kind.into()));
        dict.insert(EvalKey("data".into()), EvalValue::Object(Arc::new(data)));
        EvalValue::Object(Arc::new(dict))
    }
}

/// A formula failure. Context wrappers preserve the underlying error variant.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// The source could not be split into tokens. `position` counts characters from the start
    /// of the source.
    Lexical {
        position: usize,
        kind: LexError,
    },
    /// `token_index` is a zero-based token offset, including expanded dice tokens.
    Syntax {
        token_index: usize,
        kind: SyntaxError,
    },
    /// A value of the wrong type, as in `1 + [2]` or `len(5)`.
    Type(Message),
    /// An argument of the right type but an unacceptable value, such as a negative count.
    InvalidArgument(Message),
    /// Integer division or remainder by zero. (Float division by zero gives `inf` or NaN.)
    DivisionByZero(Message),
    /// An integer result outside the `i64` range, or a float that cannot be represented.
    Overflow(Message),
    /// A math function outside its domain, such as `sqrt(-1)` or `ln(0)`.
    NumericDomain(Message),
    /// A name with no binding. `available` lists the visible names, to help spot typos.
    UnknownVariable {
        name: Arc<str>,
        available: String,
    },
    /// `value.member` where the value has no such key and its type no such method. `value` is a
    /// short rendering of the value.
    UnknownMember {
        member: String,
        value: String,
    },
    /// A dictionary lookup `dict[key]` for a key that is absent.
    UnknownKey {
        key: String,
    },
    /// Uses `i128` to represent both signed formula indexes and native `usize` indexes.
    IndexOutOfBounds {
        index: i128,
        length: usize,
    },
    /// A function was called with the wrong number of arguments. For methods, the counts
    /// include the receiver.
    Arity {
        function: String,
        expected: ArgumentCount,
        actual: usize,
    },
    /// The call depth exceeded the engine's limit (see [`crate::FormulaEngine::with_max_rec`]).
    /// `call_chain` describes the innermost calls.
    RecursionLimit {
        limit: usize,
        call_chain: String,
    },
    /// One evaluation tried to use more memory than the engine's memory limit
    /// (see [`crate::FormulaEngine::with_max_alloc`]). Sizes are in bytes; `used` is live
    /// memory when the [`crate::TrackingAllocator`] is installed, cumulative otherwise.
    AllocationLimit {
        requested: usize,
        used: usize,
        limit: usize,
    },
    /// The system allocator refused an allocation that was within the memory limit,
    /// or any allocation when the limit is disabled.
    AllocationFailed {
        requested: usize,
    },
    /// One evaluation took more steps than the engine's step limit
    /// (see [`crate::FormulaEngine::with_max_steps`]).
    StepLimit {
        limit: u64,
    },
    /// A built-in function could not be resolved, usually while deserializing a value that
    /// refers to a built-in missing from [`crate::builtins::ALL_BUILTINS`].
    InvalidBuiltin {
        name: String,
        reason: String,
    },
    /// A string that cannot be converted to an integer, as in `int('abc')`.
    InvalidInteger {
        value: String,
        source: ParseIntError,
    },
    /// A string that cannot be converted to a float, as in `float('abc')`.
    InvalidFloat {
        value: String,
        source: ParseFloatError,
    },
    /// The joker `_` used outside of a partial application, or as a `$_` substitution.
    InvalidJoker,
    InvalidIdentifier {
        value: String,
    },
    /// An unclosed spliced formula in a format string, such as `${...` without a closing `}`.
    UnclosedFormula,
    /// An error explicitly raised by the formula's `error` builtin.
    User(Message),
    MissingBuiltin {
        name: String,
        message: String,
    },
    /// An allocation was attempted when allocations are forbidden by the engine.
    ForbiddenAllocation(Option<&'static str>),
    /// Wraps another error with a description of where it happened ("in function foo", "in
    /// argument 2", ...). [`Error::without_context`] strips these layers.
    Context {
        message: String,
        source: Box<Error>,
    },
    /// A miscellaneous error with a custom message.
    Misc {
        message: String,
    },
    /// An error raised by the host's own code, such as a Python exception raised by a
    /// function the host registered. Kept as is, so the host can recover it with
    /// [`HostError::downcast_ref`] once the evaluation fails.
    Host(HostError),
}

/// A host error carried through an evaluation. Cloning shares it.
///
/// Two host errors are equal only when they are the same error.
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
    /// Adds diagnostic context without erasing the underlying error type.
    ///
    /// During an evaluation that forbids allocations the error is returned unchanged: the
    /// context would need a boxed copy of the error and an owned message.
    pub fn context(self, message: impl Into<String>) -> Self {
        if alloc_forbidden() {
            return self;
        }
        Self::Context {
            message: message.into(),
            source: Box::new(self),
        }
    }

    /// Returns the typed formula error beneath any diagnostic context wrappers.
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

    /// The error as a formula dictionary, as given to the handler of `try(f, handler)`:
    ///
    /// ```text
    /// {kind: "IndexOutOfBounds", msg: "Index 5 out of bounds: ...", data: {index: 5, length: 3}}
    /// ```
    ///
    /// `kind` is the name of the innermost variant (context layers are skipped), `msg` is the
    /// full message including context, and `data` holds the variant's fields. Lexical and
    /// syntax errors nest their own `{kind, data}` under `data.source`.
    pub fn to_dict(&self) -> EvalValue {
        let source = self.without_context();
        let mut dict = IndexMap::new();
        let mut data = IndexMap::new();
        let kind = match source {
            Error::Lexical { position, kind } => {
                data.insert(EvalKey("position".into()), EvalValue::Int(*position as i64));
                data.insert(EvalKey("source".into()), kind.to_dict());
                "Lexical"
            },
            Error::Syntax { token_index, kind } => {
                data.insert(EvalKey("index".into()), EvalValue::Int(*token_index as i64));
                data.insert(EvalKey("source".into()), kind.to_dict());

                "Syntax"
            },
            Error::Type(_) => {
                //data.insert("type".into(), EvalValue::String(tp.clone().into()));
                "Type"
            },
            Error::InvalidArgument(_) => {
                //data.insert("arg".into(), EvalValue::String(arg.clone().into()));
                "InvalidArgument"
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
                data.insert(EvalKey("name".into()), EvalValue::String(name.clone().into()));
                "UnknownVariable"
            },
            Error::UnknownMember { member, value } => {
                data.insert(EvalKey("member".into()), EvalValue::String(member.clone().into()));
                data.insert(EvalKey("value".into()), EvalValue::String(value.clone().into()));
                "UnknownMember"
            },
            Error::UnknownKey { key } => {
                data.insert(EvalKey("key".into()), EvalValue::String(key.clone().into()));
                "UnknownKey"
            },
            Error::IndexOutOfBounds { index, length } => {
                data.insert(EvalKey("index".into()), EvalValue::Int(*index as i64));
                data.insert(EvalKey("length".into()), EvalValue::Int(*length as i64));
                "IndexOutOfBounds"
            },
            Error::Arity { function, expected, actual } => {
                data.insert(EvalKey("function".into()), EvalValue::String(function.clone().into()));
                data.insert(EvalKey("expected".into()), expected.to_dict());
                data.insert(EvalKey("actual".into()), EvalValue::Int(*actual as i64));
                "Arity"
            },
            Error::RecursionLimit { limit, call_chain: _ } => {
                data.insert(EvalKey("limit".into()), EvalValue::Int(*limit as i64));
                // data.insert("call_chain".into(), EvalValue::Array(call_chain.iter().map(|s| EvalValue::String(s.clone().into())).collect()));
                "RecursionLimit"
            },
            Error::AllocationLimit { requested, used, limit } => {
                data.insert(EvalKey("requested".into()), EvalValue::Int(*requested as i64));
                data.insert(EvalKey("used".into()), EvalValue::Int(*used as i64));
                data.insert(EvalKey("limit".into()), EvalValue::Int(*limit as i64));
                "AllocationLimit"
            },
            Error::AllocationFailed { requested } => {
                data.insert(EvalKey("requested".into()), EvalValue::Int(*requested as i64));
                "AllocationFailed"
            },
            Error::StepLimit { limit } => {
                // Saturate: a limit above i64::MAX is effectively unlimited anyway.
                data.insert(EvalKey("limit".into()), EvalValue::Int(i64::try_from(*limit).unwrap_or(i64::MAX)));
                "StepLimit"
            },
            Error::InvalidBuiltin { name, reason: _ } => {
                data.insert(EvalKey("name".into()), EvalValue::String(name.clone().into()));
                // data.insert("reason".into(), EvalValue::String(reason.clone().into()));
                "InvalidBuiltin"
            },
            Error::InvalidInteger { value, source: _ } => {
                data.insert(EvalKey("value".into()), EvalValue::String(value.clone().into()));
                "InvalidInteger"
            },
            Error::InvalidFloat { value, source: _ } => {
                data.insert(EvalKey("value".into()), EvalValue::String(value.clone().into()));
                "InvalidFloat"
            },
            Error::InvalidJoker => {
                "InvalidJoker"
            },
            Error::InvalidIdentifier { value } => {
                data.insert(EvalKey("value".into()), EvalValue::String(value.clone().into()));
                "InvalidIdentifier"
            },
            Error::UnclosedFormula => {
                "UnclosedFormula"
            },
            Error::ForbiddenAllocation(msg) => {
                if let Some(msg) = msg {
                    data.insert(EvalKey("message".into()), EvalValue::String((*msg).into()));
                }
                "ForbiddenAllocation"
            },
            Error::MissingBuiltin { name, message } => {
                data.insert(EvalKey("name".into()), EvalValue::String(name.clone().into()));
                data.insert(EvalKey("message".into()), EvalValue::String(message.clone().into()));
                "MissingBuiltin"
            },
            Error::Context { message: _, source } => {
                data.insert(EvalKey("source".into()), source.to_dict());
                "Context"
            },
            Error::Misc { message } => {
                data.insert(EvalKey("message".into()), EvalValue::String(message.clone().into()));
                "Misc"
            }
            Error::Host(error) => {
                data.insert(EvalKey("message".into()), EvalValue::String(error.to_string().into()));
                "Host"
            }
        };
        dict.insert(EvalKey("kind".into()), EvalValue::String(kind.into()));
        dict.insert(EvalKey("msg".into()), EvalValue::String(self.to_string().into()));
        dict.insert(EvalKey("data".into()), EvalValue::Object(Arc::from(data)));
        EvalValue::Object(Arc::from(dict))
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
            Self::InvalidBuiltin { name, reason } => {
                write!(f, "Invalid builtin `{name}`: {reason}")?
            }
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

/// Internal convenience for attaching context only when an operation fails.
pub(crate) trait ResultContext<T> {
    /// Wraps the error, if any, in [`Error::Context`] with `message`.
    fn context(self, message: impl Into<String>) -> Result<T>;
    /// Like `context`, but only builds the message when there is an error.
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

pub(crate) use {bail, error};
