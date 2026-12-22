//! Tokenizer, parser, runtime values, and evaluator for the formula language.
//!
//! The recursive-descent parser implements explicit precedence levels. Evaluation is
//! dynamically typed through [`EvalValue`] and uses the deterministic RNG owned by
//! [`FormulaEngine`]. Strings returned by formulas are not recursively evaluated unless
//! they are passed through a later explicit resolution step.
use crate::builtins::{GLOBAL_ENV, T_METHODS};
use crate::err::{bail, error, ArgumentCount, Error, LexError, Result, ResultContext, SyntaxError};
use indexmap::{IndexMap, IndexSet};
use rand::{Rng, SeedableRng, RngExt};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashSet, VecDeque};
use std::sync::Arc;
use serde::de::{Error as DeError};
use std::sync::LazyLock as Lazy;
use std::hash::Hash;
use std::sync::LazyLock;

/// Interned name of the `int` type, shared to avoid allocating it for every type error.
pub static INT: Lazy<Arc<str>> = Lazy::new(|| Arc::from("int"));
/// Interned name of the `float` type.
pub static FLOAT: Lazy<Arc<str>> = Lazy::new(|| Arc::from("float"));
/// Interned name of the `bool` type.
pub static BOOL: Lazy<Arc<str>> = Lazy::new(|| Arc::from("bool"));
/// Interned name of the `str` type.
pub static STR: Lazy<Arc<str>> = Lazy::new(|| Arc::from("str"));
/// Interned name of the `list` type.
pub static LIST: Lazy<Arc<str>> = Lazy::new(|| Arc::from("list"));
/// Interned name of the `dict` type.
pub static DICT: Lazy<Arc<str>> = Lazy::new(|| Arc::from("dict"));
/// Interned name of the `null` type.
pub static NULL: Lazy<Arc<str>> = Lazy::new(|| Arc::from("null"));
/// Interned name of the function type. The formula language spells it `func`.
pub static FUNCTION: Lazy<Arc<str>> = Lazy::new(|| Arc::from("func"));
/// Interned name of the `type` type (the type of type values such as `int`).
pub static TYPE: Lazy<Arc<str>> = Lazy::new(|| Arc::from("type"));

/// A first-class formula type. Calling a type converts one value to that type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EvalType {
    /// The type of `null`. It has no literal of its own (`null` is the value); it prints as `type(null)`.
    Null,
    /// `true` and `false`.
    Bool,
    /// 64-bit signed integers.
    Int,
    /// 64-bit IEEE floats, including `inf`, `-inf` and `nan`.
    Float,
    /// Immutable UTF-8 text.
    Str,
    /// Ordered sequences of values.
    List,
    /// Insertion-ordered maps from any hashable value to a value.
    Dict,
    /// Built-in functions and user closures.
    Func,
    /// Type values themselves, so that `type(int) == type`.
    Type,
}

impl EvalType {
    /// Returns the name of the type as written in formulas (`"int"`, `"func"`, ...).
    ///
    /// Unlike [`Display`](std::fmt::Display), the null type is named plainly `"null"`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Float => "float",
            Self::Str => "str",
            Self::List => "list",
            Self::Dict => "dict",
            Self::Func => "func",
            Self::Type => "type",
        }
    }

    /// Recognizes reserved type literals. `null` remains the null value literal.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "bool" => Self::Bool,
            "int" => Self::Int,
            "float" => Self::Float,
            "str" => Self::Str,
            "list" => Self::List,
            "dict" => Self::Dict,
            "func" => Self::Func,
            "type" => Self::Type,
            _ => return None,
        })
    }

    /// Converts a value, returning a type error for unsupported conversions.
    pub fn convert(self, value: &EvalValue) -> Result<EvalValue> {
        match (self, value) {
            (Self::Type, _) => Ok(EvalValue::Type(value.value_type())),
            (Self::Bool, _) => Ok(EvalValue::Bool(value.truthy())),
            (Self::Int, _) => Ok(EvalValue::Int(value.to_i64()?)),
            (Self::Float, _) => Ok(EvalValue::Float(value.to_f64()?)),
            (Self::Str, _) => Ok(EvalValue::String(value.to_string().into())),
            (Self::Null, EvalValue::Null)
            | (Self::List, EvalValue::Array(_))
            | (Self::Dict, EvalValue::Object(_))
            | (Self::Func, EvalValue::Func(_)) => Ok(value.clone()),
            (Self::List, EvalValue::String(text)) => Ok(EvalValue::Array(
                text.chars().map(|ch| EvalValue::String(ch.to_string().into())).collect(),
            )),
            (Self::List, EvalValue::Object(entries)) => Ok(EvalValue::Array(
                entries.keys().cloned().map(|key| key.0).collect(),
            )),
            (Self::Dict, EvalValue::Array(entries)) => {
                let mut result = IndexMap::new();
                for entry in entries.iter() {
                    let EvalValue::Array(pair) = entry else {
                        bail!(Type, "dict requires a list of [key, value] pairs");
                    };
                    let [key, value] = pair.as_ref() else {
                        bail!(Type, "dict requires [key, value] pairs");
                    };
                    result.insert(EvalKey(key.clone()), value.clone());
                }
                Ok(EvalValue::Object(Arc::new(result)))
            }
            _ => bail!(Type, "Cannot convert {} to {}", value.diagnostic(), self.name()),
        }
    }

    /// Like [`convert`](Self::convert), but refuses the conversions that allocate when the
    /// engine forbids allocations.
    pub fn checked_convert(self, value: &EvalValue, engine: &FormulaEngine) -> Result<EvalValue> {
        self.check_alloc(value, engine)?;
        self.convert(value)
    }

    /// Refuses converting `value` to this type when that allocates and the engine forbids it.
    fn check_alloc(self, value: &EvalValue, engine: &FormulaEngine) -> Result<()> {
        match (self, value) {
            (Self::Str, _) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to convert to a str when allocation are not allowed"))),
            (Self::List, EvalValue::String(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to convert a str to a list when allocation are not allowed"))),
            (Self::List, EvalValue::Object(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to convert a dict to a list when allocation are not allowed"))),
            (Self::Dict, EvalValue::Array(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to convert a list to a dict when allocation are not allowed"))),
            _ => Ok(()),
        }
    }
}


/// Writes the type as formula source: its name, except the null type, which is written
/// `type(null)` so that a formatted AST does not turn it into the null *value*.
impl std::fmt::Display for EvalType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Keep the null type distinct from the null value in formatted ASTs.
        if *self == Self::Null {
            f.write_str("type(null)")
        } else {
            f.write_str(self.name())
        }
    }
}

/// A wrapper around `EvalValue` used as a key in hash maps, ensuring proper hashing and equality semantics.
/// It ensure that NaN values are equal to each other and that the hashing and equality semantics are consistent with the intended behavior for use as keys in hash maps.
/// Also that +0.0 == -0.0 for hashing and equality purposes.
#[derive(Debug, Clone)]
pub struct EvalKey(pub EvalValue);
/// Hashes the wrapped value consistently with [`EvalKey`]'s equality: all NaNs hash alike,
/// and so do `0.0` and `-0.0`.
impl Hash for EvalKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

/// Key equality is *strict* ([`EvalValue::total_strict_eq`]): `1`, `1.0` and `true` are
/// three different keys, while NaN equals NaN.
impl PartialEq for EvalKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_strict_eq(&other.0)
    }
}
impl Eq for EvalKey {}
impl EvalValue {
    /// Feeds the value into `state` for use as a dictionary key.
    ///
    /// Each variant writes a distinct tag byte first, so values of different types never
    /// collide by construction. NaNs and signed zeros are normalized to match
    /// [`total_strict_eq`](Self::total_strict_eq). Dictionaries hash their entries in sorted
    /// key order, so two dictionaries with the same entries hash alike whatever their insertion
    /// order. Functions hash by identity (the address of their shared allocation).
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            EvalValue::Null => {
                state.write_u8(0);
            }
            EvalValue::Bool(b) => {
                state.write_u8(1);
                b.hash(state);
            }
            EvalValue::Int(i) => {
                state.write_u8(2);
                i.hash(state);
            }
            EvalValue::Float(f) => {
                state.write_u8(3);
                if f.is_nan() {
                    f64::NAN.to_bits().hash(state);
                } else if *f == 0.0 { // for +0.0 and -0.0
                    0.0f64.to_bits().hash(state);
                } else {
                    f.to_bits().hash(state);
                }
            }
            EvalValue::String(s) => {
                state.write_u8(4);
                s.hash(state);
            }
            EvalValue::Array(arr) => {
                state.write_u8(5);
                for item in arr.iter() {
                    item.hash(state);
                }
            }
            EvalValue::Object(obj) => {
                state.write_u8(6);
                // Hash each key-value pair in the object.
                let mut pairs: Vec<_> = obj.iter().collect(); 
                pairs.sort_by(|(k1, _), (k2, _)| k1.0.total_strict_cmp(&k2.0));
                for (key, value) in pairs {
                    key.hash(state);
                    value.hash(state);
                }
            }
            EvalValue::Func(func) => {
                state.write_u8(7);
                Arc::as_ptr(func).hash(state);
            }
            EvalValue::Type(t) => {
                state.write_u8(8);
                t.hash(state);
            }
        }
    }
}
/// Writes the key as formula source ([`EvalValue::repr`]), so string keys appear quoted.
impl std::fmt::Display for EvalKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.repr())
    }
}

/// Builds a key from anything that converts into an [`EvalValue`], e.g. `EvalKey::from("name")`.
impl<T> From<T> for EvalKey where EvalValue: From<T> {
    fn from(value: T) -> Self {
        EvalKey(EvalValue::from(value))
    }
}

/// Compares an integer and a float, taking into account the exact bounds of i64 and the precision of f64.
fn cmp_int_float(i: i64, f: f64) -> Ordering {
    // Every i64 becomes a finite float, so rounding cannot
    // affect its position relative to infinities or NaNs.
    if !f.is_finite() {
        return (i as f64).total_cmp(&f);
    }

    // Exact bounds: -2^63 inclusive, +2^63 exclusive.
    const UPPER: f64 = 9_223_372_036_854_775_808.0;
    const LOWER: f64 = -UPPER;

    if f < LOWER {
        return Ordering::Greater;
    }
    if f >= UPPER {
        return Ordering::Less;
    }

    let whole = f as i64; // Truncates toward zero.

    match i.cmp(&whole) {
        Ordering::Equal => (i as f64).total_cmp(&f),
        order => order,
    }
}

/// Represents a value understood by the formula language at runtime.
#[derive(Clone, Debug)]
pub enum EvalValue {
    /// The absence of a value. Falsy.
    Null,
    /// A boolean. In arithmetic and comparisons it behaves like `0` or `1`.
    Bool(bool),
    /// A 64-bit signed integer. Arithmetic is checked and fails with an overflow error.
    Int(i64),
    /// A 64-bit float. Compares exactly against integers (see `cmp_int_float`).
    Float(f64),
    /// Immutable text, shared so that cloning a value never copies the characters.
    String(Arc<str>),
    /// An immutable list. Operations that "modify" a list build a new one.
    Array(Arc<[EvalValue]>),
    /// An immutable dictionary that remembers insertion order.
    Object(Arc<IndexMap<EvalKey, EvalValue>>),
    /// A callable: a built-in or a user closure.
    Func(Arc<Function>),
    /// A type value such as `int`, which converts its argument when called.
    Type(EvalType),
}
/// Formula equality (`==`): numbers compare by value across `int`, `float` and `bool`
/// (so `1 == 1.0 == true`), NaN is not equal to itself, lists and dictionaries compare
/// element by element, and functions compare by definition. Values of otherwise unrelated
/// types are never equal.
///
/// For the stricter equality used by dictionary keys, see [`EvalValue::total_strict_eq`].
impl PartialEq for EvalValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (EvalValue::Null, EvalValue::Null) => true,
            (EvalValue::Bool(a), EvalValue::Bool(b)) => a == b,
            (EvalValue::Int(a), EvalValue::Int(b)) => a == b,
            (EvalValue::Float(a), EvalValue::Float(b)) => a == b,
            (EvalValue::Int(a), EvalValue::Float(b)) => cmp_int_float(*a, *b) == Ordering::Equal,
            (EvalValue::Int(a), EvalValue::Bool(true)) => *a == 1,
            (EvalValue::Int(a), EvalValue::Bool(false)) => *a == 0,
            (EvalValue::Bool(true), EvalValue::Int(b)) => *b == 1,
            (EvalValue::Bool(false), EvalValue::Int(b)) => *b == 0,
            (EvalValue::Float(a), EvalValue::Bool(true)) => *a == 1.0,
            (EvalValue::Float(a), EvalValue::Bool(false)) => *a == 0.0,
            (EvalValue::Bool(true), EvalValue::Float(b)) => *b == 1.0,
            (EvalValue::Bool(false), EvalValue::Float(b)) => *b == 0.0,
            (EvalValue::Float(a), EvalValue::Int(b)) => cmp_int_float(*b, *a) == Ordering::Equal,
            (EvalValue::String(a), EvalValue::String(b)) => a == b,
            (EvalValue::Array(a), EvalValue::Array(b)) => a == b,
            (EvalValue::Object(a), EvalValue::Object(b)) => a == b,
            (EvalValue::Func(a), EvalValue::Func(b)) => a == b,
            (EvalValue::Type(a), EvalValue::Type(b)) => a == b,
            _ => false,
        }
    }
}
/// Formula ordering (`<`, `<=`, ...): numbers (including booleans) compare by value,
/// strings lexicographically by Unicode scalar value, and lists lexicographically.
/// `null` equals `null` and types compare in declaration order. Dictionaries, functions
/// and mixed types are unordered (`None`), which comparison operators report as a type
/// error. For a total order used by sorting, see
/// [`EvalValue::total_cmp`].
impl PartialOrd for EvalValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (EvalValue::Int(a), EvalValue::Int(b)) => a.partial_cmp(b),
            (EvalValue::Float(a), EvalValue::Float(b)) => a.partial_cmp(b),
            (EvalValue::Int(a), EvalValue::Float(b)) => cmp_int_float(*a, *b).into(),
            (EvalValue::Float(a), EvalValue::Int(b)) => cmp_int_float(*b, *a).reverse().into(),
            (EvalValue::String(a), EvalValue::String(b)) => a.partial_cmp(b),
            (EvalValue::Bool(a), EvalValue::Bool(b)) => a.partial_cmp(b),
            (EvalValue::Null, EvalValue::Null) => Some(Ordering::Equal),
            (EvalValue::Type(a), EvalValue::Type(b)) => a.partial_cmp(b),
            (EvalValue::Array(a), EvalValue::Array(b)) => a.partial_cmp(b),
            (EvalValue::Int(a), EvalValue::Bool(true)) => (*a).partial_cmp(&1),
            (EvalValue::Int(a), EvalValue::Bool(false)) => (*a).partial_cmp(&0),
            (EvalValue::Bool(true), EvalValue::Int(b)) => (1).partial_cmp(b),
            (EvalValue::Bool(false), EvalValue::Int(b)) => (0).partial_cmp(b),
            (EvalValue::Float(a), EvalValue::Bool(true)) => (*a).partial_cmp(&1.0),
            (EvalValue::Float(a), EvalValue::Bool(false)) => (*a).partial_cmp(&0.0),
            (EvalValue::Bool(true), EvalValue::Float(b)) => (1.0).partial_cmp(b),
            (EvalValue::Bool(false), EvalValue::Float(b)) => (0.0).partial_cmp(b),
            _ => None,
        }
    }
}
/// Lets host code compare a value directly with an integer, e.g. `value > 3`.
/// Only numbers and booleans are comparable; anything else gives `None`.
impl PartialOrd<i64> for EvalValue {
    fn partial_cmp(&self, other: &i64) -> Option<Ordering> {
        match self {
            EvalValue::Int(a) => a.partial_cmp(other),
            EvalValue::Float(a) => cmp_int_float(*other, *a).reverse().into(),
            EvalValue::Bool(true) => (1).partial_cmp(other),
            EvalValue::Bool(false) => (0).partial_cmp(other),
            _ => None,
        }
    }
}
/// Mirror of `PartialOrd<i64> for EvalValue`, so the integer can be on the left.
impl PartialOrd<EvalValue> for i64 {
    fn partial_cmp(&self, other: &EvalValue) -> Option<Ordering> {
        return other.partial_cmp(self).map(|o| o.reverse());
    }
}
/// Mirror of `PartialEq<i64> for EvalValue`.
impl PartialEq<EvalValue> for i64 {
    fn eq(&self, other: &EvalValue) -> bool {
        other == self
    }
}
/// `value == 3` from host code. Numbers compare by value, but a boolean equals every
/// integer with the same truthiness: `EvalValue::Bool(true) == 5` holds here, whereas in a
/// formula only `1` equals `true`.
impl PartialEq<i64> for EvalValue {
    fn eq(&self, other: &i64) -> bool {
        match self {
            EvalValue::Int(a) => a == other,
            EvalValue::Float(a) => cmp_int_float(*other, *a) == Ordering::Equal,
            EvalValue::Bool(true) => *other != 0,
            EvalValue::Bool(false) => *other == 0,
            _ => false,
        }
    }
}
/// Lets host code compare a value directly with a float, e.g. `value < 0.5`.
impl PartialOrd<f64> for EvalValue {
    fn partial_cmp(&self, other: &f64) -> Option<Ordering> {
        match self {
            EvalValue::Int(a) => cmp_int_float(*a, *other).into(),
            EvalValue::Float(a) => a.partial_cmp(other),
            EvalValue::Bool(true) => (1.0).partial_cmp(other),
            EvalValue::Bool(false) => (0.0).partial_cmp(other),
            _ => None,
        }
    }
}
/// `value == 0.5` from host code. Numbers compare by value, but a boolean equals every
/// float with the same truthiness (`true` equals `2.5`), unlike formula `==`.
impl PartialEq<f64> for EvalValue {
    fn eq(&self, other: &f64) -> bool {
        match self {
            EvalValue::Int(a) => cmp_int_float(*a, *other) == Ordering::Equal,
            EvalValue::Float(a) => *a == *other,
            EvalValue::Bool(true) => *other != 0.0,
            EvalValue::Bool(false) => *other == 0.0,
            _ => false,
        }
    }
}
/// Mirror of `PartialOrd<f64> for EvalValue`.
impl PartialOrd<EvalValue> for f64 {
    fn partial_cmp(&self, other: &EvalValue) -> Option<Ordering> {
        return other.partial_cmp(self).map(|o| o.reverse());
    }
}
/// Mirror of `PartialEq<f64> for EvalValue`.
impl PartialEq<EvalValue> for f64 {
    fn eq(&self, other: &EvalValue) -> bool {
        other == self
    }
}
/// Lets host code compare a value directly with a boolean. Numbers are compared by their
/// truthiness (`false < true`), so `5` compares equal to `true`. Other values give `None`.
impl PartialOrd<bool> for EvalValue {
    fn partial_cmp(&self, other: &bool) -> Option<Ordering> {
        match self {
            EvalValue::Bool(a) => a.partial_cmp(other),
            EvalValue::Int(a) => (*a != 0).partial_cmp(other),
            EvalValue::Float(a) => (*a != 0.0).partial_cmp(other),
            _ => None,
        }
    }
}
/// `value == true` from host code. Numbers are compared by truthiness, so every nonzero
/// number equals `true`. This is looser than formula `==`, where only `1` equals `true`.
impl PartialEq<bool> for EvalValue {
    fn eq(&self, other: &bool) -> bool {
        match self {
            EvalValue::Bool(a) => a == other,
            EvalValue::Int(a) => (*a != 0) == *other,
            EvalValue::Float(a) => (*a != 0.0) == *other,
            _ => false,
        }
    }
}
/// Mirror of `PartialOrd<bool> for EvalValue`.
impl PartialOrd<EvalValue> for bool {
    fn partial_cmp(&self, other: &EvalValue) -> Option<Ordering> {
        return other.partial_cmp(self).map(|o| o.reverse());
    }
}
/// Mirror of `PartialEq<bool> for EvalValue`.
impl PartialEq<EvalValue> for bool {
    fn eq(&self, other: &EvalValue) -> bool {
        other == self
    }
}
/// Lets host code compare a string value with a `&str`; other values give `None`.
impl PartialOrd<str> for EvalValue {
    fn partial_cmp(&self, other: &str) -> Option<Ordering> {
        match self {
            EvalValue::String(a) => (**a).partial_cmp(other),
            _ => None,
        }
    }
}
/// `value == *"text"` from host code; only string values can be equal.
impl PartialEq<str> for EvalValue {
    fn eq(&self, other: &str) -> bool {
        match self {
            EvalValue::String(a) => **a == *other,
            _ => false,
        }
    }
}
/// Mirror of `PartialOrd<str> for EvalValue`.
impl PartialOrd<EvalValue> for str {
    fn partial_cmp(&self, other: &EvalValue) -> Option<Ordering> {
        return other.partial_cmp(self).map(|o| o.reverse());
    }
}
/// Mirror of `PartialEq<str> for EvalValue`.
impl PartialEq<EvalValue> for str {
    fn eq(&self, other: &EvalValue) -> bool {
        other == self
    }
}
/// A readable rendering close to formula syntax: strings in double quotes (without
/// escaping), floats always with a decimal point (`2.0`), `inf`/`-inf`/`nan` by name,
/// lists as `[a, b]` and dictionaries as `{"key": value}`.
///
/// This is not guaranteed to parse back. Use [`EvalValue::repr`] for valid, escaped
/// formula source and [`EvalValue::display`] for user-facing text without quotes.
impl std::fmt::Display for EvalValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvalValue::Null => write!(f, "null"),
            EvalValue::Bool(value) => write!(f, "{}", value),
            EvalValue::Int(value) => write!(f, "{}", value),
            EvalValue::Float(value) => {
                if value.is_nan() {
                    write!(f, "nan")
                } else if value.is_infinite() {
                    if value.is_sign_negative() {
                        write!(f, "-inf")
                    } else {
                        write!(f, "inf")
                    }
                } else if value.fract() == 0.0 {
                    write!(f, "{value:.1}")
                } else {
                    write!(f, "{}", value)
                }
            },
            EvalValue::String(value) => write!(f, "\"{}\"", value),
            EvalValue::Array(values) => {
                let strings: Vec<String> = values.iter().map(|v| v.to_string()).collect();
                write!(f, "[{}]", strings.join(", "))
            }
            EvalValue::Object(values) => {
                let strings: Vec<String> = values
                    .iter()
                    .map(|(k, v)| format!("\"{}\": {}", &k.0, v))
                    .collect();
                write!(f, "{{{}}}", strings.join(", "))
            }
            EvalValue::Func(func) => write!(f, "{func}"),
            EvalValue::Type(value_type) => write!(f, "{value_type}"),
        }
    }
}

/// Formats positional arguments for a call-site error without losing their values or types.
fn diagnostic_arguments(arguments: &[EvalValue]) -> String {
    if arguments.is_empty() {
        return "no arguments".to_owned();
    }
    format!(
        "arguments [{}]",
        arguments
            .iter()
            .enumerate()
            .map(|(index, value)| format!("{}: {}", index + 1, value.diagnostic()))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Produces a compact source-like representation of an AST node for call-stack context.
fn diagnostic_expression(expression: &Expr) -> String {
    let rendered = expression.to_string().replace('\n', "\\n");
    let mut characters = rendered.chars();
    let shortened = characters.by_ref().take(240).collect::<String>();
    if characters.next().is_some() {
        format!("{shortened}…")
    } else {
        shortened
    }
}
/// Deserializes through [`EvalValueSerializer`], then rebuilds the runtime value. Built-in
/// functions are looked up by name in the current registry, so an unknown name fails.
impl<'de> Deserialize<'de> for EvalValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let deser = EvalValueSerializer::deserialize(deserializer)?;
        Self::try_from(deser).map_err(|err| <D as serde::Deserializer<'de>>::Error::custom(err))
    }
}
/// Serializes through [`EvalValueSerializer`], which represents non-finite floats
/// explicitly and stores built-ins by name, so every value round-trips with any serde format.
impl Serialize for EvalValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        EvalValueSerializer::from(self).serialize(serializer)
    }
}

/// Serde-friendly mirror of [`EvalValue`].
///
/// It exists because the runtime representation is not directly serializable: values share
/// data through `Arc`, dictionaries can have any value as key (which many formats like JSON
/// cannot express), built-in functions are Rust pointers, and formats like JSON have no
/// `NaN` or infinity. Here, keys become [`EvalObjSerializer`] pairs, non-finite floats get
/// their own variants and built-ins are stored by name.
///
/// It also implements a total order and hashing, so serialized values can be compared or
/// deduplicated without rebuilding them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EvalValueSerializer {
    Null,
    Bool(bool),
    Int(i64),
    /// A finite float. Non-finite floats use `Nan`, `PosInf` or `NegInf` instead.
    Float(f64),
    /// A float NaN (formats like JSON cannot represent it as a number).
    Nan,
    /// Positive float infinity.
    PosInf,
    /// Negative float infinity.
    NegInf,
    String(String),
    Array(Box<[EvalValueSerializer]>),
    /// A dictionary as an ordered list of key/value pairs, so non-string keys survive formats
    /// whose maps only accept string keys.
    Object(Box<[EvalObjSerializer]>),
    /// A function: either a closure with its captures, or a built-in by name.
    Func(Box<FunctionSerializer>),
    Type(EvalType),
}
/// Converts a runtime value, splitting non-finite floats into their own variants and
/// replacing built-in function pointers by their names. This copies the whole value.
impl From<&EvalValue> for EvalValueSerializer {
    fn from(value: &EvalValue) -> Self {
        match value {
            EvalValue::Null => EvalValueSerializer::Null,
            EvalValue::Bool(b) => EvalValueSerializer::Bool(*b),
            EvalValue::Int(i) => EvalValueSerializer::Int(*i),
            EvalValue::Float(f) => {
                if f.is_nan() {
                    return EvalValueSerializer::Nan;
                }
                if f.is_infinite() {
                    if f.is_sign_positive() {
                        return EvalValueSerializer::PosInf;
                    } else {
                        return EvalValueSerializer::NegInf;
                    }
                }
                EvalValueSerializer::Float(*f)
            },
            EvalValue::String(s) => EvalValueSerializer::String(s.to_string()),
            EvalValue::Array(arr) => {
                let serialized_arr: Box<[EvalValueSerializer]> =
                    arr.iter().map(EvalValueSerializer::from).collect::<Box<[EvalValueSerializer]>>();
                EvalValueSerializer::Array(serialized_arr)
            }
            EvalValue::Object(obj) => {
                let serialized_obj: Box<[EvalObjSerializer]> =
                    obj.iter()
                        .map(|(k, v)| EvalObjSerializer { key: EvalValueSerializer::from(&k.0), value: EvalValueSerializer::from(v) })
                        .collect::<Vec<EvalObjSerializer>>().into();
                EvalValueSerializer::Object(serialized_obj)
            }
            EvalValue::Func(func) => EvalValueSerializer::Func(Box::new(FunctionSerializer::from(func.as_ref()))),
            EvalValue::Type(value_type) => EvalValueSerializer::Type(*value_type),
        }
    }
}
/// Rebuilds a runtime value.
///
/// # Errors
///
/// Fails when a serialized built-in function is not registered in [`builtins::ALL_BUILTINS`],
/// or when a serialized closure body is not a valid expression.
impl TryFrom<EvalValueSerializer> for EvalValue {
    type Error = crate::err::Error;
    fn try_from(value: EvalValueSerializer) -> Result<Self, crate::err::Error> {
        Ok(match value {
            EvalValueSerializer::Null => EvalValue::Null,
            EvalValueSerializer::Bool(b) => EvalValue::Bool(b),
            EvalValueSerializer::Int(i) => EvalValue::Int(i),
            EvalValueSerializer::Float(f) => EvalValue::Float(f),
            EvalValueSerializer::Nan => EvalValue::Float(f64::NAN),
            EvalValueSerializer::PosInf => EvalValue::Float(f64::INFINITY),
            EvalValueSerializer::NegInf => EvalValue::Float(f64::NEG_INFINITY),
            EvalValueSerializer::Type(value_type) => EvalValue::Type(value_type),
            EvalValueSerializer::String(s) => EvalValue::String(Arc::from(s)),
            EvalValueSerializer::Array(arr) => {
                let deserialized_arr: Arc<[EvalValue]> =
                    arr.into_vec().into_iter().map(|value| EvalValue::try_from(value)).collect::<Result<Vec<EvalValue>, crate::err::Error>>()?.into();
                EvalValue::Array(deserialized_arr)
            }
            EvalValueSerializer::Object(obj) => {
                let deserialized_obj: Arc<IndexMap<EvalKey, EvalValue>> =
                    obj.into_iter()
                        .map(|EvalObjSerializer { key, value }| Ok((EvalKey(EvalValue::try_from(key)?), EvalValue::try_from(value)?)))
                        .collect::<Result<IndexMap<EvalKey, EvalValue>, crate::err::Error>>()?.into();
                EvalValue::Object(deserialized_obj)
            }
            EvalValueSerializer::Func(func) => {
                let func = Function::try_from(*func)?;
                EvalValue::Func(Arc::new(func))
            }
        })
    }
}

/// One dictionary entry of an [`EvalValueSerializer::Object`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EvalObjSerializer {
    /// The entry's key, which can be any value.
    pub key: EvalValueSerializer,
    /// The entry's value.
    pub value: EvalValueSerializer,
}

/// Equality defined by the total order ([`Ord`]), so it is consistent with sorting and
/// hashing: NaN equals NaN, `0.0` equals `-0.0`, and all functions are equal.
impl PartialEq for EvalValueSerializer {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for EvalValueSerializer {}
/// Hashing consistent with [`Ord`]: each variant writes a distinct tag, dictionaries hash
/// their entries in sorted order, and functions hash only their tag (they are all equal).
impl std::hash::Hash for EvalValueSerializer {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            EvalValueSerializer::Null => {
                state.write_u8(0);
            }
            EvalValueSerializer::Bool(value) => {
                state.write_u8(1);
                state.write_u8(*value as u8);
            }
            EvalValueSerializer::Int(value) => {
                state.write_u8(2);
                state.write_i64(*value);
            }
            EvalValueSerializer::Float(value) => {
                state.write_u8(3);
                state.write_u64(value.to_bits());
            }
            EvalValueSerializer::Nan => {
                state.write_u8(4);
            }
            EvalValueSerializer::PosInf => {
                state.write_u8(5);
            }
            EvalValueSerializer::NegInf => {
                state.write_u8(6);
            }
            EvalValueSerializer::Type(value) => {
                state.write_u8(7);
                value.hash(state);
            }
            EvalValueSerializer::String(value) => {
                state.write_u8(8);
                value.hash(state);
            }
            EvalValueSerializer::Array(value) => {
                state.write_u8(9);
                for item in value {
                    item.hash(state);
                }
            }
            EvalValueSerializer::Object(value) => {
                state.write_u8(10);
                let mut sorted = value.iter().collect::<Vec<_>>();
                sorted.sort();
                for obj in sorted {
                    obj.hash(state);
                }
            }
            EvalValueSerializer::Func(_) => {
                state.write_u8(11);
            }
        }
    }
}
/// A total order over serialized values, used to sort and deduplicate them.
///
/// Values of different kinds are ordered by kind:
/// `null < bool < -inf < finite floats < +inf < nan < int < str < list < dict < func < type`.
/// Within a kind: numbers by value, strings lexicographically, lists first by length and
/// then element by element, dictionaries by their sorted entries. All functions are equal.
impl Ord for EvalValueSerializer {
    fn cmp(&self, other: &Self) -> Ordering {
        use std::cmp::Ordering;
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a.cmp(b),
            (Self::Float(a), Self::Float(b)) => {
                if a.is_nan() && b.is_nan() {
                    Ordering::Equal
                } else if *a == 0.0 && *b == 0.0 {
                    Ordering::Equal
                } else {
                    a.total_cmp(b)
                }
            },
            (Self::String(a), Self::String(b)) => a.cmp(b),
            (Self::PosInf, Self::PosInf) => Ordering::Equal,
            (Self::NegInf, Self::NegInf) => Ordering::Equal,
            (Self::Nan, Self::Nan) => Ordering::Equal,
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Null, Self::Null) => Ordering::Equal,
            (Self::Array(a), Self::Array(b)) => {
                let len_cmp = a.len().cmp(&b.len());
                if len_cmp != Ordering::Equal {
                    return len_cmp;
                }
                for (item_a, item_b) in a.iter().zip(b.iter()) {
                    let cmp = item_a.cmp(item_b);
                    if cmp != Ordering::Equal {
                        return cmp;
                    }
                }
                Ordering::Equal
            },
            (Self::Object(a), Self::Object(b)) => {
                let mut entries_a: Vec<_> = a.iter().collect();
                let mut entries_b: Vec<_> = b.iter().collect();
                entries_a.sort();
                entries_b.sort();
                entries_a.cmp(&entries_b)
            },
            (Self::Null, _) => Ordering::Less,
            (_, Self::Null) => Ordering::Greater,
            (Self::Bool(_), _) => Ordering::Less,
            (_, Self::Bool(_)) => Ordering::Greater,
            (Self::NegInf, _) => Ordering::Less,
            (_, Self::NegInf) => Ordering::Greater,
            (Self::Float(_), _) => Ordering::Less,
            (_, Self::Float(_)) => Ordering::Greater,
            (Self::PosInf, _) => Ordering::Less,
            (_, Self::PosInf) => Ordering::Greater,
            (Self::Nan, _) => Ordering::Less,
            (_, Self::Nan) => Ordering::Greater,
            (Self::Int(_), _) => Ordering::Less,
            (_, Self::Int(_)) => Ordering::Greater,
            (Self::String(_), _) => Ordering::Less,
            (_, Self::String(_)) => Ordering::Greater,
            (Self::Array(_), _) => Ordering::Less,
            (_, Self::Array(_)) => Ordering::Greater,
            (Self::Object(_), _) => Ordering::Less,
            (_, Self::Object(_)) => Ordering::Greater,
            (Self::Func(_), Self::Func(_)) => Ordering::Equal,
            (Self::Func(_), Self::Type(_)) => Ordering::Less,
            (Self::Type(_), Self::Func(_)) => Ordering::Greater,
            (Self::Type(a), Self::Type(b)) => a.cmp(b),
        }
    }
}
/// Always `Some`, from the total order.
impl PartialOrd for EvalValueSerializer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Classifies formula evaluation and conversion failures.
#[derive(Clone, Debug, PartialEq)]
pub enum EvalError {
    /// A value could not be read as a number.
    InvalidNumber,
    /// A value cannot be serialized.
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

impl EvalValue {

    /// Returns whether this value is considered true by formula semantics.
    pub fn truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(value) => *value,
            Self::Int(value) => *value != 0,
            Self::Float(value) => *value != 0.0,
            Self::String(value) => !value.is_empty(),
            Self::Array(value) => !value.is_empty(),
            Self::Object(value) => !value.is_empty(),
            Self::Func(_) | Self::Type(_) => true,
        }
    }

    /// Describes a runtime value for an error message without flooding the terminal.
    ///
    /// The rendered value is escaped and capped at 180 characters, then followed by its
    /// formula-language type. This makes type errors identify the actual offending value.
    pub fn diagnostic(&self) -> String {
        // Shared lists can stand for gigabytes of text, and an error message only keeps
        // the first 180 characters: render the whole value only when it is small.
        const FULL: usize = 4096;
        let full = if text_size_bound(self, FULL) < FULL {
            self.repr().to_string()
        } else {
            let mut prefix = String::new();
            self.write_repr_prefix(&mut prefix, 720);
            prefix
        };
        let rendered = full
            .replace('\\', "\\\\")
            .replace('\n', "\\n")
            .replace('\r', "\\r")
            .replace('\t', "\\t");
        let mut characters = rendered.chars();
        let shortened = characters.by_ref().take(180).collect::<String>();
        let rendered = if characters.next().is_some() {
            format!("{shortened}…")
        } else {
            shortened
        };
        format!("{rendered} (type {})", self.type_name())
    }
    /// Converts integers, floats, booleans, and numeric strings to `i64`.
    ///
    /// Floats are truncated using Rust's numeric cast semantics.
    ///
    /// # Errors
    ///
    /// Returns an error for non-numeric strings and unsupported value types.
    pub fn to_i64(&self) -> Result<i64> {
        match self {
            Self::Int(value) => Ok(*value),
            Self::Float(value) => Ok(*value as i64),
            Self::Bool(value) => Ok(if *value { 1 } else { 0 }),
            Self::String(value) => value.parse::<i64>().map_err(|source| {
                Error::InvalidInteger { value: self.diagnostic(), source }
            }),
            _ => bail!(Type,
                "Cannot convert {} to an integer: only int, float, bool, and numeric strings are accepted",
                self.diagnostic()
            ),
        }
    }
    /// Converts integers, floats, booleans, and numeric strings to `f64`.
    ///
    /// # Errors
    ///
    /// Returns an error for non-numeric strings and unsupported value types.
    pub fn to_f64(&self) -> Result<f64> {
        match self {
            Self::Int(value) => Ok(*value as f64),
            Self::Float(value) => Ok(*value),
            Self::Bool(value) => Ok(if *value { 1.0 } else { 0.0 }),
            Self::String(value) => value.parse::<f64>().map_err(|source| {
                Error::InvalidFloat { value: self.diagnostic(), source }
            }),
            _ => bail!(Type,
                "Cannot convert {} to a number: only int, float, bool, and numeric strings are accepted",
                self.diagnostic()
            ),
        }
    }

    /// Formats the value using the string conventions of the formula language.
    /// Gives information on the value and its type in a human-readable format.
    /// 
    /// There is no guarantee that the output can be parsed back into the same value.
    pub fn repr(&self) -> Arc<str> {
        match self {
            Self::Null => "null".into(),
            Self::Bool(true) => "true".into(),
            Self::Bool(false) => "false".into(),
            Self::Int(value) => value.to_string().into(),
            Self::Float(value) => {
                if value.is_nan() {
                    "nan".into()
                } else if value.is_infinite() {
                    if value.is_sign_negative() {
                        "-inf".into()
                    } else {
                        "inf".into()
                    }
                } else {
                    format!("{value:.?}").into()
                }
            }
            Self::String(value) => format!("{:?}", value).into(),
            Self::Array(values) => format!(
                "[{}]",
                values
                    .iter()
                    .map(|value| match value {
                        Self::String(text) => format!("'{text}'").into(),
                        _ => value.repr(),
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            )
            .into(),
            Self::Object(values) => format!(
                "{{{}}}",
                values
                    .iter()
                    .map(|(key, value)| format!("{key}: {}", value.repr()))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
            .into(),
            Self::Func(func) => format!("{}", func).into(),
            Self::Type(value_type) => value_type.to_string().into(),
        }
    }

    /// Writes approximately the first `limit` bytes of [`repr`](Self::repr) to `out`,
    /// without building the rest. Returns `true` once `limit` is reached.
    fn write_repr_prefix(&self, out: &mut String, limit: usize) -> bool {
        /// Appends `text` as a single-quoted, escaped literal, stopping once `out` reaches `limit` bytes.
        fn quoted(out: &mut String, text: &str, limit: usize) {
            let room = limit.saturating_sub(out.len());
            let end = text.char_indices().nth(room).map_or(text.len(), |(index, _)| index);
            out.push_str(&format!("{:?}", &text[..end]));
        }
        match self {
            Self::String(text) => quoted(out, text, limit),
            Self::Array(values) => {
                out.push('[');
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    if out.len() >= limit {
                        return true;
                    }
                    if let Self::String(text) = value {
                        let room = limit.saturating_sub(out.len());
                        let end = text.char_indices().nth(room).map_or(text.len(), |(index, _)| index);
                        out.push('\'');
                        out.push_str(&text[..end]);
                        out.push('\'');
                    } else if value.write_repr_prefix(out, limit) {
                        return true;
                    }
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (index, (key, value)) in entries.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    if out.len() >= limit || key.0.write_repr_prefix(out, limit) {
                        return true;
                    }
                    out.push_str(": ");
                    if value.write_repr_prefix(out, limit) {
                        return true;
                    }
                }
                out.push('}');
            }
            _ => out.push_str(&self.repr()),
        }
        out.len() >= limit
    }

    /// Returns the formula-language name of this value type.
    pub fn type_name(&self) -> Arc<str> {
        match self {
            Self::Null => NULL.clone(),
            Self::Bool(_) => BOOL.clone(),
            Self::Int(_) => INT.clone(),
            Self::Float(_) => FLOAT.clone(),
            Self::String(_) => STR.clone(),
            Self::Array(_) => LIST.clone(),
            Self::Object(_) => DICT.clone(),
            Self::Func(_) => FUNCTION.clone(),
            Self::Type(_) => TYPE.clone(),
        }
    }

    /// Returns the first-class type represented by `type(value)` in formulas.
    pub fn value_type(&self) -> EvalType {
        match self {
            Self::Null => EvalType::Null,
            Self::Bool(_) => EvalType::Bool,
            Self::Int(_) => EvalType::Int,
            Self::Float(_) => EvalType::Float,
            Self::String(_) => EvalType::Str,
            Self::Array(_) => EvalType::List,
            Self::Object(_) => EvalType::Dict,
            Self::Func(_) => EvalType::Func,
            Self::Type(_) => EvalType::Type,
        }
    }

    /// Returns `true` for values that can be called with `value(...)`: functions and types.
    pub fn is_callable(&self) -> bool {
        matches!(self, Self::Func(_) | Self::Type(_))
    }

    /// Returns a direct data member without consulting the type's method registry.
    ///
    /// Dictionary keys use string members. Lists and strings accept
    /// integer indexes (including negative indexes); the dotted numeric form is accepted for
    /// lists for compatibility with `liste.0`.
    fn direct_member(
        &self,
        member: &EvalValue,
    ) -> Result<Option<EvalValue>> {
        match (self, member) {
            (Self::Object(values), key) => Ok(values.get(&EvalKey(key.clone())).cloned()),
            /*
            (Self::Object(values), Self::Int(key)) => {
                Ok(values.get(key.to_string().as_str()).cloned())
            }
            */
            (Self::Array(values), Self::Int(index)) => {
                let index = normalize_index(*index, values.len())?;
                Ok(values.get(index).cloned())
            }
            /*
            (Self::Array(values), Self::String(index)) => {
                let Ok(index) = index.parse::<i64>() else {
                    return Ok(None);
                };
                let index = normalize_index(index, values.len())?;
                Ok(values.get(index).cloned())
            }
            */
            (Self::String(_), Self::Int(_)) if crate::err::alloc_forbidden() => Err(Error::ForbiddenAllocation(Some(
                "Attempted to index a str when allocations are not allowed",
            ))),
            (Self::String(value), Self::Int(index)) => {
                let c = if *index >= 0 {
                    value.chars().nth(*index as usize)
                } else {
                    value.chars().rev().nth((-index - 1) as usize)
                };
                if let Some(c) = c {
                    Ok(Some(Self::String(String::from(c).into())))
                } else {
                    Err(Error::IndexOutOfBounds { index: *index as i128, length: value.chars().count() })
                }
            }
            _ => Ok(None),
        }
    }

    /// Returns the registry of methods exposed by this value type.
    fn method_registry(&self) -> Option<&'static IndexMap<Arc<str>, EvalValue>> {
        match self {
            Self::Array(_) => Some(&*builtins::ARRAY_METHODS),
            Self::Object(_) => Some(&*builtins::OBJECT_METHODS),
            Self::String(_) => Some(&*builtins::STRING_METHODS),
            Self::Int(_) => Some(&*builtins::INT_METHODS),
            Self::Float(_) => Some(&*builtins::FLOAT_METHODS),
            Self::Type(t) => {
                T_METHODS.get(t).map(|reg| &**reg)
            },
            _ => None,
        }
    }

    /// Resolves one dictionary key, indexed item, or registered method.
    ///
    /// Direct data always takes precedence over a method with the same name. Only strings and
    /// integers may be used as members. Method values are returned as ordinary
    /// [`EvalValue::Func`] values; the evaluator supplies the receiver when a registered method
    /// is called with postfix syntax.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported member types, invalid indexes, or unknown members.
    pub fn get_member(
        &self,
        member: &EvalValue,
    ) -> Result<EvalValue> {
        if let Some(value) = self.direct_member(member)? {
            return Ok(value);
        }
        if let Self::String(name) = member {
            if let Some(method) = self
                .method_registry()
                .and_then(|registry| registry.get(name.as_ref()))
            {
                return Ok(method.clone());
            }
        }
        if crate::err::alloc_forbidden() {
            // Describing the member and the value allocates.
            return Err(Error::UnknownMember { member: String::new(), value: String::new() });
        }
        Err(Error::UnknownMember { member: member.diagnostic(), value: self.diagnostic() })
    }

    /// Calls this value as a built-in or user-defined function.
    ///
    /// User-defined functions accept extra positional arguments, expose the complete list as
    /// `args`, and bind the leading arguments to their declared parameter names. Their lexical
    /// captures are combined with the dynamic runtime portion of the caller's environment.
    ///
    /// # Errors
    ///
    /// Returns an error when this value is not callable, when too few arguments are supplied,
    /// when the shared function-call depth limit is reached, or when the called function fails.
    pub fn call(
        self,
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        match self {
            Self::Type(value_type) => formula.with_call_frame(CallName::Static(value_type.name()), |formula| {
                expect_arity(value_type.name(), arguments, 1)?;
                value_type.check_alloc(&arguments[0], formula)?;
                match (value_type, &arguments[0]) {
                    (EvalType::Str, value) => {
                        formula.charge_text(value)?;
                    }
                    (EvalType::List, EvalValue::String(text)) => {
                        formula.charge_items::<EvalValue>(text.len())?;
                    }
                    (EvalType::List, EvalValue::Object(entries)) => {
                        formula.charge_items::<EvalValue>(entries.len())?;
                    }
                    (EvalType::Dict, EvalValue::Array(entries)) => {
                        formula.charge_items::<(EvalKey, EvalValue, u64)>(entries.len())?;
                    }
                    _ => {}
                }
                value_type.checked_convert(&arguments[0], formula)
            }).with_context(|| format!("Conversion to `{value_type}` failed with {}", diagnostic_arguments(arguments))),
            Self::Func(function) => match function.as_ref() {
                Function::Builtin(name, function) => formula
                    .with_call_frame(CallName::Named(name.clone()), |formula| function(arguments, formula, env))
                    .with_context(|| {
                        format!(
                            "Call to builtin `{name}` failed with {}",
                            diagnostic_arguments(arguments)
                        )
                    }),
                Function::Deferred(name) => {
                    let builtin = formula.find_builtin(name)?;
                    formula
                        .with_call_frame(CallName::Named(name.clone()), |formula| builtin(arguments, formula, env))
                        .with_context(|| {
                            format!(
                                "Call to builtin `{name}` failed with {}",
                                diagnostic_arguments(arguments)
                            )
                        })
                },
                Function::User(function) => {
                    // The name is only formatted if an error needs it.
                    let name = CallName::User(function.definition.parameters.clone());
                    formula
                        .with_call_frame(name.clone(), |formula| {
                            formula.call_user_function(function, arguments, env, &name)
                        })
                        .with_context(|| {
                            format!(
                                "Function call failed with {}",
                                diagnostic_arguments(arguments)
                            )
                        })
                },
            },
            value => bail!(Type,
                "Cannot call {}: this value is not callable",
                value.diagnostic()
            ),
        }
    }

    /// Formula `+`.
    ///
    /// - Two integers add with overflow checking; mixing an integer and a float gives a float.
    /// - A bool is converted to an integer (`true` to `1`, `false` to `0`).
    /// - Two strings, or two lists, are concatenated.
    /// - Two dictionaries are merged: the right-hand entries win, and keep the position of
    ///   the left-hand key when they replace one.
    ///
    /// Nothing is ever converted to text implicitly, so `"a" + 1` is an error.
    ///
    /// # Errors
    ///
    /// A type error for any other pair of operands; an overflow error when integers overflow.
    pub fn try_add(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Ok(Self::Int(a.checked_add(*b).ok_or_else(|| Error::Overflow("Integer addition overflow".into()))?)),
            (Self::Int(a), Self::Bool(b)) => {
                let b = if *b {1} else {0};
                Ok(Self::Int(a.checked_add(b).ok_or_else(|| Error::Overflow("Integer addition overflow".into()))?))
            },
            (Self::Bool(a), Self::Int(b)) => {
                let a: i64 = if *a {1} else {0};
                Ok(Self::Int(a.checked_add(*b).ok_or_else(|| Error::Overflow("Integer addition overflow".into()))?))
            },
            (Self::Bool(a), Self::Bool(b)) => {
                let a = if *a {1} else {0};
                let b = if *b {1} else {0};
                Ok(Self::Int(a + b))
            },
            (Self::Float(a), Self::Float(b)) => Ok(Self::Float(a + b)),
            (Self::Int(a), Self::Float(b)) => Ok(Self::Float((*a as f64) + b)),
            (Self::Float(a), Self::Int(b)) => Ok(Self::Float(a + (*b as f64))),
            (Self::String(a), Self::String(b)) => Ok(Self::String(format!("{a}{b}").into()).into()),
            (Self::Array(a), Self::Array(b)) => {
                Ok(Self::Array(a.iter().chain(b.iter()).cloned().collect()))
            }
            (Self::Object(a), Self::Object(b)) => {
                let mut merged = a.clone();
                Arc::make_mut(&mut merged).extend((**b).clone());
                Ok(Self::Object(merged))
            }
            _ => bail!(Type,
                "Cannot add {} and {}: both values must be compatible numbers, two strings, two lists, or two dictionaries",
                self.diagnostic(),
                other.diagnostic()
            ),
        }
    }
    /// Like [`try_add`](Self::try_add), but checks the engine's allocation policy for str, list, and dict (concatenations).
    pub fn checked_try_add(&self, other: &Self, engine: &FormulaEngine) -> Result<Self> {
        match (self, other) {
            (Self::Array(_), Self::Array(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to concatenate lists when allocations are not allowed"))),
            (Self::String(_), Self::String(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to concatenate strs when allocations are not allowed"))),
            (Self::Object(_), Self::Object(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to concatenate dicts when allocations are not allowed"))),
            _ => self.try_add(other),
        }
    }
    /// Formula `-` on numbers. Two integers subtract with overflow checking; any float makes
    /// the result a float.
    ///
    /// # Errors
    ///
    /// A type error unless both operands are integers or floats (booleans are refused); an
    /// overflow error when integers overflow.
    pub fn try_sub(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Ok(Self::Int(a.checked_sub(*b).ok_or_else(|| Error::Overflow("Integer subtraction overflow".into()))?)),
            (Self::Float(a), Self::Float(b)) => Ok(Self::Float(a - b)),
            (Self::Int(a), Self::Float(b)) => Ok(Self::Float((*a as f64) - b)),
            (Self::Float(a), Self::Int(b)) => Ok(Self::Float(a - (*b as f64))),
            _ => bail!(Type,
                "Cannot subtract {} and {}: both values must be numeric",
                self.diagnostic(),
                other.diagnostic()
            ),
        }
    }
    /// Formula `*`.
    ///
    /// - Numbers multiply as for [`try_add`](Self::try_add): checked for integers, float as
    ///   soon as one side is a float.
    /// - A bool is converted to an integer (`true` to `1`, `false` to `0`).
    /// - A string and an integer, in either order, repeat the string (`"ab" * 3 == "ababab"`).
    ///
    /// When called from a formula, the size of a repeated string is checked against the
    /// engine's memory limit before this runs. Called directly from Rust, it is not.
    ///
    /// # Errors
    ///
    /// A type error for other operands, an invalid-argument error for a negative repetition
    /// count, and an overflow error when integers overflow.
    pub fn try_mul(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Bool(b)) => {
                if *b {
                    Ok(Self::Int(*a))
                } else {
                    Ok(Self::Int(0))
                }
            },
            (Self::Bool(a), Self::Int(b)) => {
                if *a {
                    Ok(Self::Int(*b))
                } else {
                    Ok(Self::Int(0))
                }
            },
            (Self::Bool(a), Self::Bool(b)) => Ok(EvalValue::Int(if *a && *b {1} else {0})),
            (Self::Int(a), Self::Int(b)) => Ok(Self::Int(a.checked_mul(*b).ok_or_else(|| Error::Overflow("Integer multiplication overflow".into()))?)),
            (Self::Float(a), Self::Float(b)) => Ok(Self::Float(a * b)),
            (Self::Int(a), Self::Float(b)) => Ok(Self::Float((*a as f64) * b)),
            (Self::Float(a), Self::Int(b)) => Ok(Self::Float(a * (*b as f64))),
            (Self::String(a), Self::Int(b)) 
            | (Self::Int(b), Self::String(a)) => {
                if *b < 0 {
                    bail!(InvalidArgument,
                        "Cannot multiply {} by {}: a string repetition count cannot be negative",
                        self.diagnostic(),
                        other.diagnostic()
                    );
                }
                if *b == 1 {
                    Ok(Self::String(a.clone()))
                } else {
                    Ok(Self::String((*a).repeat(*b as usize).into()))
                }
            }
            (Self::Array(arr), Self::Int(b))
            | (Self::Int(b), Self::Array(arr)) => {
                if *b < 0 {
                    bail!(InvalidArgument,
                        "Cannot multiply {} by {}: an array repetition count cannot be negative",
                        self.diagnostic(),
                        other.diagnostic()
                    );
                }
                if *b == 1 {
                    Ok(Self::Array(arr.clone()))
                } else {
                    let n = arr.len() as u128 * (*b as u128);
                    if n > usize::MAX as u128 {
                        bail!(InvalidArgument,
                            "Cannot multiply {} by {}: resulting array would be too large",
                            self.diagnostic(),
                            other.diagnostic()
                        );
                    }
                    Ok(Self::Array(arr.iter().cloned().cycle().take(arr.len() * (*b as usize)).collect()))
                }
            },
            _ => bail!(Type,
                "Cannot multiply {} and {}: both values must be numeric, or one must be a string and the other an integer",
                self.diagnostic(),
                other.diagnostic()
            ),
        }
    }
    /// Checked multiplication that respects the allocation rules of the engine.
    pub fn checked_try_mul(&self, other: &Self, engine: &FormulaEngine) -> Result<Self> {
        match (self, other) {
            (Self::String(_), Self::Int(count)) if *count != 1 && !engine.allow_alloc => {Err(Error::ForbiddenAllocation(Some("Attempted to repeat a str when allocations are not allowed")))},
            (Self::Int(count), Self::String(_)) if *count != 1 && !engine.allow_alloc => {Err(Error::ForbiddenAllocation(Some("Attempted to repeat a str when allocations are not allowed")))},
            (Self::Array(_), Self::Int(count)) if *count != 1 && !engine.allow_alloc => {Err(Error::ForbiddenAllocation(Some("Attempted to repeat a list when allocations are not allowed")))},
            (Self::Int(count), Self::Array(_)) if *count != 1 && !engine.allow_alloc => {Err(Error::ForbiddenAllocation(Some("Attempted to repeat a list when allocations are not allowed")))},
            _ => self.try_mul(other),
        }
    }
    /// Formula `/`: true division. The result is always a float, even for two integers
    /// (`7 / 2 == 3.5`). Use [`try_floor_div`](Self::try_floor_div) for integer division.
    ///
    /// # Errors
    ///
    /// A type error unless both operands are integers or floats; a division-by-zero error when
    /// the divisor is zero (`0` or `0.0`), rather than producing an infinity.
    pub fn try_div(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(DivisionByZero, "Cannot divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                Ok(Self::Float((*a as f64) / (*b as f64)))
            }
            (Self::Float(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(DivisionByZero, "Cannot divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                Ok(Self::Float(a / b))
            }
            (Self::Int(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(DivisionByZero, "Cannot divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                Ok(Self::Float((*a as f64) / b))
            }
            (Self::Float(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(DivisionByZero, "Cannot divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                Ok(Self::Float(a / (*b as f64)))
            }
            _ => bail!(Type,
                "Cannot divide {} by {}: both values must be numeric",
                self.diagnostic(),
                other.diagnostic()
            ),
        }
    }
    /// Formula `%`: the remainder of a division.
    ///
    /// The sign convention give a remainder with the sign of the *divisor*, like Python (`-7.0 % 2.0 == 1.0`).
    ///
    /// # Errors
    ///
    /// A type error unless both operands are integers or floats; a division-by-zero error for a
    /// zero divisor; an overflow error for `i64::MIN % -1`.
    pub fn try_mod(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(DivisionByZero, "Cannot compute {} modulo {}: modulo by zero", self.diagnostic(), other.diagnostic());
                }
                let (_q, r) = checked_floor_div_mod(*a, *b)?;
                Ok(Self::Int(r))
            }
            (Self::Float(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(DivisionByZero, "Cannot compute {} modulo {}: modulo by zero", self.diagnostic(), other.diagnostic());
                }
                let (_q, r) = checked_floor_div_float(*a, *b)?;
                Ok(Self::Float(r))
            }
            (Self::Int(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(DivisionByZero, "Cannot compute {} modulo {}: modulo by zero", self.diagnostic(), other.diagnostic());
                }
                let a = *a as f64;
                let b = *b;
                let (_q, r) = checked_floor_div_float(a, b)?;
                Ok(Self::Float(r))
            }
            (Self::Float(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(DivisionByZero, "Cannot compute {} modulo {}: modulo by zero", self.diagnostic(), other.diagnostic());
                }
                let a = *a;
                let b = *b as f64;
                let (_q, r) = checked_floor_div_float(a, b)?;
                Ok(Self::Float(r))
            }
            _ => bail!(Type,
                "Cannot compute the remainder of {} and {}: both values must be numeric",
                self.diagnostic(),
                other.diagnostic()
            ),
        }
    }
    /// Formula `//`: division rounded down, towards negative infinity, as in Python
    /// (`-7 // 2 == -4`). Two integers give an integer; any float gives a float.
    ///
    /// # Errors
    ///
    /// A type error unless both operands are integers or floats; a division-by-zero error for a
    /// zero divisor; an overflow error for `i64::MIN // -1`.
    pub fn try_floor_div(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(DivisionByZero, "Cannot floor-divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                let (q, _r) = checked_floor_div_mod(*a, *b)?;
                Ok(Self::Int(q))
            }
            (Self::Float(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(DivisionByZero, "Cannot floor-divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                let (q, _r) = checked_floor_div_float(*a, *b)?;
                Ok(Self::Float(q))
            }
            (Self::Int(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(DivisionByZero, "Cannot floor-divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                let (q, _r) = checked_floor_div_float(*a as f64, *b)?;
                Ok(Self::Float(q))
            }
            (Self::Float(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(DivisionByZero, "Cannot floor-divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                let (q, _r) = checked_floor_div_float(*a, *b as f64)?;
                Ok(Self::Float(q))
            }
            _ => bail!(Type,
                "Cannot floor-divide {} by {}: both values must be numeric",
                self.diagnostic(),
                other.diagnostic()
            ),
        }
    }

    /// Define a total ordering comparison between two `EvalValue` instances.
    /// 
    /// Values of different types are compared according to a predefined ordering:
    /// null < int, bool and float < string < array < dict < func
    /// 
    /// lists and dictionaries are compared lexicographically based on their elements or key-value pairs.
    pub fn total_cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (EvalValue::Int(a), EvalValue::Int(b)) => a.cmp(b),
            (EvalValue::Float(a), EvalValue::Float(b)) => {
                if a.is_nan() && b.is_nan() {
                    Ordering::Equal
                } else if *a == 0.0 && *b == 0.0 {
                    Ordering::Equal
                } else {
                    a.total_cmp(b)
                }
            },
            (EvalValue::Int(a), EvalValue::Float(b)) => cmp_int_float(*a, *b).into(),
            (EvalValue::Float(a), EvalValue::Int(b)) => cmp_int_float(*b, *a).reverse().into(),
            (EvalValue::String(a), EvalValue::String(b)) => a.cmp(b),
            (EvalValue::Bool(a), EvalValue::Bool(b)) => a.cmp(b),
            (EvalValue::Null, EvalValue::Null) => Ordering::Equal,
            (EvalValue::Array(a), EvalValue::Array(b)) => {
                let len_cmp = a.len().cmp(&b.len());
                if len_cmp != Ordering::Equal {
                    return len_cmp;
                }
                for (item_a, item_b) in a.iter().zip(b.iter()) {
                    let cmp = item_a.total_cmp(item_b);
                    if cmp != Ordering::Equal {
                        return cmp;
                    }
                }
                Ordering::Equal
            },
            (EvalValue::Object(a), EvalValue::Object(b)) => {
                let mut entries_a: Vec<_> = a.iter().collect();
                let mut entries_b: Vec<_> = b.iter().collect();
                entries_a.sort_by(|(k1, _), (k2, _)| k1.0.total_cmp(&k2.0));
                entries_b.sort_by(|(k1, _), (k2, _)| k1.0.total_cmp(&k2.0));
                for ((k1, v1), (k2, v2)) in entries_a.iter().zip(entries_b.iter()) {
                    let key_cmp = k1.0.total_cmp(&k2.0);
                    if key_cmp != Ordering::Equal {
                        return key_cmp;
                    }
                    let value_cmp = v1.total_cmp(v2);
                    if value_cmp != Ordering::Equal {
                        return value_cmp;
                    }
                }
                entries_a.len().cmp(&entries_b.len())
            },
            (EvalValue::Int(a), EvalValue::Bool(true)) => (*a).cmp(&1),
            (EvalValue::Int(a), EvalValue::Bool(false)) => (*a).cmp(&0),
            (EvalValue::Bool(true), EvalValue::Int(b)) => (1).cmp(b),
            (EvalValue::Bool(false), EvalValue::Int(b)) => (0).cmp(b),
            (EvalValue::Float(a), EvalValue::Bool(true)) => (*a).total_cmp(&1.0),
            (EvalValue::Float(a), EvalValue::Bool(false)) => (*a).total_cmp(&0.0),
            (EvalValue::Bool(true), EvalValue::Float(b)) => (1.0f64).total_cmp(b),
            (EvalValue::Bool(false), EvalValue::Float(b)) => (0.0f64).total_cmp(b),
            (EvalValue::Null, _) => Ordering::Less,
            (_, EvalValue::Null) => Ordering::Greater,
            (EvalValue::Int(_), _) => Ordering::Less,
            (_, EvalValue::Int(_)) => Ordering::Greater,
            (EvalValue::Bool(_), _) => Ordering::Less,
            (_, EvalValue::Bool(_)) => Ordering::Greater,
            (EvalValue::Float(_), _) => Ordering::Less,
            (_, EvalValue::Float(_)) => Ordering::Greater,
            (EvalValue::String(_), _) => Ordering::Less,
            (_, EvalValue::String(_)) => Ordering::Greater,
            (EvalValue::Array(_), _) => Ordering::Less,
            (_, EvalValue::Array(_)) => Ordering::Greater,
            (EvalValue::Object(_), _) => Ordering::Less,
            (_, EvalValue::Object(_)) => Ordering::Greater,
            (EvalValue::Func(_), EvalValue::Func(_)) => Ordering::Equal,
            (EvalValue::Func(_), EvalValue::Type(_)) => Ordering::Less,
            (EvalValue::Type(_), EvalValue::Func(_)) => Ordering::Greater,
            (EvalValue::Type(a), EvalValue::Type(b)) => a.cmp(b),
        }
    }
    /// similar to `total_cmp` but with stricter rules for numbers and bools
    /// 
    /// Values of different types are compared according to a predefined ordering:
    /// null < bool < float < int < string < array < dict < func
    pub fn total_strict_cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (EvalValue::Int(a), EvalValue::Int(b)) => a.cmp(b),
            (EvalValue::Float(a), EvalValue::Float(b)) => {
                if a.is_nan() && b.is_nan() {
                    Ordering::Equal
                } else if *a == 0.0 && *b == 0.0 {
                    Ordering::Equal
                } else {
                    a.total_cmp(b)
                }
            },
            (EvalValue::String(a), EvalValue::String(b)) => a.cmp(b),
            (EvalValue::Bool(a), EvalValue::Bool(b)) => a.cmp(b),
            (EvalValue::Null, EvalValue::Null) => Ordering::Equal,
            (EvalValue::Array(a), EvalValue::Array(b)) => {
                let len_cmp = a.len().cmp(&b.len());
                if len_cmp != Ordering::Equal {
                    return len_cmp;
                }
                for (item_a, item_b) in a.iter().zip(b.iter()) {
                    let cmp = item_a.total_strict_cmp(item_b);
                    if cmp != Ordering::Equal {
                        return cmp;
                    }
                }
                Ordering::Equal
            },
            (EvalValue::Object(a), EvalValue::Object(b)) => {
                let mut entries_a: Vec<_> = a.iter().collect();
                let mut entries_b: Vec<_> = b.iter().collect();
                entries_a.sort_by(|(k1, _), (k2, _)| k1.0.total_strict_cmp(&k2.0));
                entries_b.sort_by(|(k1, _), (k2, _)| k1.0.total_strict_cmp(&k2.0));
                for ((k1, v1), (k2, v2)) in entries_a.iter().zip(entries_b.iter()) {
                    let key_cmp = k1.0.total_strict_cmp(&k2.0);
                    if key_cmp != Ordering::Equal {
                        return key_cmp;
                    }
                    let value_cmp = v1.total_strict_cmp(v2);
                    if value_cmp != Ordering::Equal {
                        return value_cmp;
                    }
                }
                entries_a.len().cmp(&entries_b.len())
            },
            (EvalValue::Null, _) => Ordering::Less,
            (_, EvalValue::Null) => Ordering::Greater,
            (EvalValue::Bool(_), _) => Ordering::Less,
            (_, EvalValue::Bool(_)) => Ordering::Greater,
            (EvalValue::Float(_), _) => Ordering::Less,
            (_, EvalValue::Float(_)) => Ordering::Greater,
            (EvalValue::Int(_), _) => Ordering::Less,
            (_, EvalValue::Int(_)) => Ordering::Greater,
            (EvalValue::String(_), _) => Ordering::Less,
            (_, EvalValue::String(_)) => Ordering::Greater,
            (EvalValue::Array(_), _) => Ordering::Less,
            (_, EvalValue::Array(_)) => Ordering::Greater,
            (EvalValue::Object(_), _) => Ordering::Less,
            (_, EvalValue::Object(_)) => Ordering::Greater,
            (EvalValue::Func(_), EvalValue::Func(_)) => Ordering::Equal,
            (EvalValue::Func(_), EvalValue::Type(_)) => Ordering::Less,
            (EvalValue::Type(_), EvalValue::Func(_)) => Ordering::Greater,
            (EvalValue::Type(a), EvalValue::Type(b)) => a.cmp(b),
        }
    }
    /// Strict equality comparison.
    /// Returns true if `self` and `other` are of the same type and have the same value.
    pub fn strict_eq(&self, other: &EvalValue) -> bool {
        match (self, other) {
            (EvalValue::Null, EvalValue::Null) => true,
            (EvalValue::Int(a), EvalValue::Int(b)) => a == b,
            (EvalValue::Float(a), EvalValue::Float(b)) => {
                if a.is_nan() && b.is_nan() {
                    true
                } else if *a == 0.0 && *b == 0.0 {
                    true
                } else {
                    a == b
                }
            },
            (EvalValue::Bool(a), EvalValue::Bool(b)) => a == b,
            (EvalValue::String(a), EvalValue::String(b)) => a == b,
            (EvalValue::Array(a), EvalValue::Array(b)) => {
                if a.len() != b.len() {
                    return false;
                }
                for (item_a, item_b) in a.iter().zip(b.iter()) {
                    if !item_a.strict_eq(item_b) {
                        return false;
                    }
                }
                true
            },
            (EvalValue::Object(a), EvalValue::Object(b)) => {
                if a.len() != b.len() {
                    return false;
                }
                for (key, value_a) in a.iter() {
                    match b.get(key) {
                        Some(value_b) => {
                            if !value_a.strict_eq(value_b) {
                                return false;
                            }
                        },
                        None => return false,
                    }
                }
                true
            },
            (EvalValue::Func(a), EvalValue::Func(b)) => Arc::ptr_eq(a, b),
            (EvalValue::Type(a), EvalValue::Type(b)) => a == b,
            _ => false,
        }
    }
    /// Total strict equality comparison. Uses total ordering.
    /// Returns true if `self` and `other` are of the same type and have the same value.
    pub fn total_strict_eq(&self, other: &EvalValue) -> bool {
        match (self, other) {
            (EvalValue::Null, EvalValue::Null) => true,
            (EvalValue::Int(a), EvalValue::Int(b)) => a == b,
            (EvalValue::Float(a), EvalValue::Float(b)) => {
                if a.is_nan() && b.is_nan() {
                    true
                } else if *a == 0.0 && *b == 0.0 {
                    true
                } else {
                    a.total_cmp(b) == std::cmp::Ordering::Equal
                }
            },
            (EvalValue::Bool(a), EvalValue::Bool(b)) => a == b,
            (EvalValue::String(a), EvalValue::String(b)) => a == b,
            (EvalValue::Array(a), EvalValue::Array(b)) => {
                if a.len() != b.len() {
                    return false;
                }
                for (item_a, item_b) in a.iter().zip(b.iter()) {
                    if !item_a.total_strict_eq(item_b) {
                        return false;
                    }
                }
                true
            },
            (EvalValue::Object(a), EvalValue::Object(b)) => {
                if a.len() != b.len() {
                    return false;
                }
                let mut sorted_a: Vec<_> = a.iter().collect();
                sorted_a.sort_by(|(key_a, _), (key_b, _)| key_a.0.total_strict_cmp(&key_b.0));
                let mut sorted_b: Vec<_> = b.iter().collect();
                sorted_b.sort_by(|(key_a, _), (key_b, _)| key_a.0.total_strict_cmp(&key_b.0));
                for ((key_a, value_a), (key_b, value_b)) in sorted_a.into_iter().zip(sorted_b.into_iter()) {
                    if key_a != key_b || !value_a.total_strict_eq(value_b) {
                        return false;
                    }
                }
                true
            },
            (EvalValue::Func(a), EvalValue::Func(b)) => Arc::ptr_eq(a, b),
            (EvalValue::Type(a), EvalValue::Type(b)) => a == b,
            _ => false,
        }
    }

    /// Wraps a Rust function as a named built-in, returning `(name, value)` ready to insert
    /// into an environment or method registry.
    ///
    /// ```
    /// # use formulas::{Env, EvalValue, FormulaEngine, Result};
    /// fn double(arguments: &[EvalValue], _: &mut FormulaEngine, _: &Env) -> Result<EvalValue> {
    ///     arguments[0].try_mul(&EvalValue::Int(2))
    /// }
    /// let (name, value) = EvalValue::func("double", double);
    /// assert_eq!(name.as_ref(), "double");
    /// assert!(value.is_callable());
    /// ```
    pub fn func(name: &str, func: fn(&[EvalValue], &mut FormulaEngine, &Env) -> Result<EvalValue>) -> (Arc<str>, Self) {
        let key: Arc<str> = Arc::from(name);
        (key.clone(), EvalValue::Func(Function::Builtin(key, Arc::new(func)).into()))
    }

    /// Renders the value on several lines, indented with tabs. `idt` is the current depth;
    /// `first_indent` says whether the first line needs indenting (it does not when the value
    /// follows a dictionary key on the same line).
    fn pretty_print_inner(&self, idt: usize, first_indent: bool) -> String {
        let indent = if first_indent { "\t".repeat(idt) } else { String::new() };
        match self {
            EvalValue::Null => format!("{indent}null"),
            EvalValue::Bool(value) => format!("{indent}{value}"),
            EvalValue::Int(value) => format!("{indent}{value}"),
            EvalValue::Float(value) => {
                if value.is_nan() {
                    format!("{indent}nan")
                } else if value.is_infinite() {
                    if value.is_sign_negative() {
                        format!("{indent}-inf")
                    } else {
                        format!("{indent}inf")
                    }
                } else if value.fract() == 0.0 {
                    format!("{indent}{value:.1}")
                } else {
                    format!("{indent}{value}")
                }
            },
            EvalValue::String(value) => format!("{indent}\"{value}\""),
            EvalValue::Array(values) => {
                let strings: Vec<String> = values.iter().map(|v| v.pretty_print_inner(idt + 1, true)).collect();
                if strings.is_empty() {
                    format!("{indent}[]")
                } else {
                    format!("{indent}[\n{}\n{indent}]", strings.join(",\n"))
                }
            }
            EvalValue::Object(values) => {
                let indentp1 = "\t".repeat(idt + 1);
                let strings: Vec<String> = values
                    .iter()
                    .map(|(k, v)| format!("{indentp1}{}: {}", &k.0.pretty_print_inner(idt+1, false), v.pretty_print_inner(idt+1, false)))
                    .collect();
                if strings.is_empty() {
                    format!("{indent}{{}}")
                } else {
                    format!("{indent}{{\n{}\n{indent}}}", strings.join(",\n"))
                }
            }
            EvalValue::Func(func) => format!("{indent}{func}"),
            EvalValue::Type(value_type) => format!("{indent}{value_type}"),
        }
    }
    /// Renders the value over several lines, with each list element and dictionary entry on
    /// its own line, indented with tabs. Scalars render as in [`Display`](std::fmt::Display).
    /// Meant for debugging and logs.
    pub fn pretty_print(&self) -> String {
        self.pretty_print_inner(0, true)
    }
    /// Renders the value as text for an end user: strings without quotes, at any depth.
    pub fn display(&self) -> String {
        match self {
            EvalValue::Null => "null".to_string(),
            EvalValue::Bool(value) => value.to_string(),
            EvalValue::Int(value) => value.to_string(),
            EvalValue::Float(value) => format!("{:.?}", value),
            EvalValue::String(value) => value.to_string(),
            EvalValue::Array(values) => {
                let strings: Vec<String> = values.iter().map(|v| v.display()).collect();
                format!("[{}]", strings.join(", "))
            }
            EvalValue::Object(values) => {
                let strings: Vec<String> = values.iter().map(|(k, v)| format!("{}: {}", k.0.display(), v.display())).collect();
                format!("{{{}}}", strings.join(", "))
            }
            EvalValue::Func(func) => func.to_string(),
            EvalValue::Type(value_type) => value_type.to_string(),
        }
    }
    /// Renders the value as raw text, using `repr` for arrays and objects (keeping quotes around strings in collections).
    pub fn display_raw(&self) -> String {
        match self {
            EvalValue::Array(arr) => {
                let strings: Vec<String> = arr.iter().map(|v| v.repr().to_string()).collect();
                format!("[{}]", strings.join(", "))
            },
            EvalValue::Object(values) => {
                let strings: Vec<String> = values.iter().map(|(k, v)| format!("{}: {}", k.0.repr().to_string(), v.repr().to_string())).collect();
                format!("{{{}}}", strings.join(", "))
            }
            other => other.display(),
        }
    }
}

/// Wraps text as a string value.
impl From<String> for EvalValue {
    fn from(value: String) -> Self {
        EvalValue::String(value.into())
    }
}
/// Wraps shared text as a string value without copying it.
impl From<Arc<str>> for EvalValue {
    fn from(value: Arc<str>) -> Self {
        EvalValue::String(value)
    }
}
/// Copies text into a string value.
impl From<&str> for EvalValue {
    fn from(value: &str) -> Self {
        EvalValue::String(value.into())
    }
}
/// Wraps an integer.
impl From<i64> for EvalValue {
    fn from(value: i64) -> Self {
        EvalValue::Int(value)
    }
}
/// Wraps a float.
impl From<f64> for EvalValue {
    fn from(value: f64) -> Self {
        EvalValue::Float(value)
    }
}
/// Wraps a boolean.
impl From<bool> for EvalValue {
    fn from(value: bool) -> Self {
        EvalValue::Bool(value)
    }
}
/// Extracts the text of a string value without copying it.
///
/// # Errors
///
/// A type error for any other value; nothing is converted to text implicitly.
impl TryFrom<EvalValue> for Arc<str> {
    type Error = crate::err::Error;

    fn try_from(value: EvalValue) -> Result<Self, Self::Error> {
        match value {
            EvalValue::String(s) => Ok(s),
            other => Err(error!(Type,
                "Cannot use {} as a string: a value of type str is required",
                other.diagnostic()
            )),
        }
    }
}
/// Extracts the text of a string value as an owned `String`.
///
/// # Errors
///
/// A type error for any other value; nothing is converted to text implicitly.
impl TryFrom<EvalValue> for String {
    type Error = crate::err::Error;

    fn try_from(value: EvalValue) -> Result<Self, Self::Error> {
        match value {
            EvalValue::String(s) => Ok(s.to_string()),
            other => Err(error!(Type,
                "Cannot use {} as a string: a value of type str is required",
                other.diagnostic()
            )),
        }
    }
}
/// Extracts an integer value. Strict: floats, booleans and numeric strings are refused.
/// Use [`EvalValue::to_i64`] for the lenient conversion.
impl TryFrom<EvalValue> for i64 {
    type Error = crate::err::Error;

    fn try_from(value: EvalValue) -> Result<Self, Self::Error> {
        match value {
            EvalValue::Int(i) => Ok(i),
            other => Err(error!(Type,
                "Cannot use {} as a strict integer: a value of type int is required",
                other.diagnostic()
            )),
        }
    }
}
/// Extracts a float value. Strict: integers are refused. Use [`EvalValue::to_f64`] for the
/// lenient conversion.
impl TryFrom<EvalValue> for f64 {
    type Error = crate::err::Error;

    fn try_from(value: EvalValue) -> Result<Self, Self::Error> {
        match value {
            EvalValue::Float(f) => Ok(f),
            other => Err(error!(Type,
                "Cannot use {} as a strict float: a value of type float is required",
                other.diagnostic()
            )),
        }
    }
}
/// Extracts a boolean value. Strict: other values are refused, even though every value has a
/// truthiness. Use [`EvalValue::truthy`] for that.
impl TryFrom<EvalValue> for bool {
    type Error = crate::err::Error;

    fn try_from(value: EvalValue) -> Result<Self, Self::Error> {
        match value {
            EvalValue::Bool(b) => Ok(b),
            other => Err(error!(Type,
                "Cannot use {} as a strict boolean: a value of type bool is required",
                other.diagnostic()
            )),
        }
    }
}

/// Origin of the binding selected by environment lookup, independent of its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingOrigin {
    /// Defined by the formula or by the environment the host passed to the evaluation.
    Local,
    /// One of the engine's globals: built-ins or values set with [`FormulaEngine::with_globals`].
    /// Closures do not capture these; they are looked up when the closure runs.
    EngineGlobal,
}

/// The value map shared by every environment created empty. A `static` (not a `const`, which
/// would build a new `LazyLock`, and so a new `Arc`, at every use), so that creating an empty
/// environment never allocates.
static EMPTY_VARS: LazyLock<Arc<IndexMap<Arc<str>, EvalValue>>> = LazyLock::new(|| Arc::new(IndexMap::new()));
/// The origin map shared by every environment created empty. See [`EMPTY_VARS`].
static EMPTY_ORIGINS: LazyLock<Arc<IndexMap<Arc<str>, BindingOrigin>>> = LazyLock::new(|| Arc::new(IndexMap::new()));

/// Number of parents an environment holds without allocating. Evaluating a user function
/// needs three (captures, globals, caller); a `let` frame needs one.
const INLINE_PARENTS: usize = 4;

/// The parents of an [`Env`], in lookup order. The first [`INLINE_PARENTS`] are stored inline;
/// only more than that allocates.
///
/// A hand-written list rather than a `SmallVec`: `SmallVec<[&'a Env<'a>; N]>` names its item
/// through an associated type, which makes `Env<'a>` invariant in `'a`. The engine relies on
/// covariance to use an `Env<'static>` where a shorter-lived one is expected.
#[derive(Clone, Debug, Default)]
struct Parents<'a> {
    len: usize,
    inline: [Option<&'a Env<'a>>; INLINE_PARENTS],
    spill: Vec<&'a Env<'a>>,
}

impl<'a> Parents<'a> {
    fn from_slice(parents: &[&'a Env<'a>]) -> Self {
        let mut result = Self::default();
        for parent in parents {
            result.push(parent);
        }
        result
    }

    fn push(&mut self, parent: &'a Env<'a>) {
        if self.len < INLINE_PARENTS {
            self.inline[self.len] = Some(parent);
            self.len += 1;
        } else {
            self.spill.push(parent);
        }
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn iter(&self) -> impl DoubleEndedIterator<Item = &'a Env<'a>> + '_ {
        self.inline[..self.len]
            .iter()
            .map(|parent| parent.expect("inline parents are filled in order"))
            .chain(self.spill.iter().copied())
    }
}

/// Number of arguments a call holds without allocating, receiver included. Calls with more
/// arguments are refused when allocations are forbidden.
pub const INLINE_ARGUMENTS: usize = 8;

/// The evaluated arguments of one call. Held on the Rust stack up to [`INLINE_ARGUMENTS`].
type Arguments = SmallVec<[EvalValue; INLINE_ARGUMENTS]>;

/// One entry of the engine's call stack. Cheap to create: a user function's name, such as
/// `fn(a, b)`, is only formatted when an error displays it.
#[derive(Clone, Debug)]
enum CallName {
    /// A builtin or registered function.
    Named(Arc<str>),
    /// A type used as a conversion function, such as `int`.
    Static(&'static str),
    /// A user-defined function, named after its parameters.
    User(Option<Arc<[BindingPattern]>>),
}

impl std::fmt::Display for CallName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Named(name) => f.write_str(name),
            Self::Static(name) => f.write_str(name),
            Self::User(parameters) => write!(
                f,
                "fn({})",
                parameters.as_deref().map(format_patterns).unwrap_or_default()
            ),
        }
    }
}

/// Stores named values exposed to formula evaluation.
///
/// Cloning an environment and adding up to four parents never allocates, and neither does
/// binding one name in a stack frame on top of it: this is what lets `let` bindings and
/// function parameters work in allocation-free evaluation.
#[derive(Clone, Debug)]
pub struct Env<'a> {
    /// Enclosing scopes, searched in order after this one's own bindings. Borrowed, so a child
    /// scope is cheap to create and drop.
    parent: Parents<'a>,
    /// A single binding searched before `vars`: the one a `let` or a function parameter adds.
    /// The name is borrowed from the formula, so creating the binding never allocates.
    local: Option<(&'a str, EvalValue)>,
    /// This scope's own bindings. Shared, so cloning an environment does not copy them.
    pub vars: Arc<IndexMap<Arc<str>, EvalValue>>,
    /// Origins of direct global bindings. An absent entry means a local binding.
    origins: Arc<IndexMap<Arc<str>, BindingOrigin>>,
}

impl std::default::Default for Env<'_> {
    fn default() -> Self {
        Self {
            parent: Parents::default(),
            local: None,
            vars: EMPTY_VARS.clone(),
            origins: EMPTY_ORIGINS.clone(),
        }
    }
}

impl<'a> Env<'a> {
    /// Creates an empty formula environment.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a scope holding the single binding `name = value` on top of `parent`.
    /// Never allocates: the name is borrowed and the parent is referenced.
    ///
    /// `name` must be a valid identifier; callers pass names from parsed binding patterns.
    pub(crate) fn frame(parent: &'a Env<'a>, name: &'a str, value: EvalValue) -> Env<'a> {
        let mut frame = Env::new();
        frame.parent.push(parent);
        frame.local = Some((name, value));
        frame
    }

    /// Creates an environment by cloning an existing map of evaluated values.
    /// Returns an error if any of the keys are not valid identifiers.
    pub fn from_index_map(values: &IndexMap<Arc<str>, EvalValue>) -> Result<Env<'static>> {
        Ok(Env {
            parent: Parents::default(),
            local: None,
            vars: Arc::from(
                values
                    .iter()
                    .map(|(key, value)| {
                        if !is_identifier(key) {
                            Err(Error::InvalidIdentifier { value: key.to_string() })
                        } else {
                            Ok((key.clone(), value.clone()))
                        }
                    })
                    .collect::<Result<IndexMap<_, _>>>()?,
            ),
            origins: EMPTY_ORIGINS.clone(),
        })
    }

    /// Like [`from_arc`](Self::from_arc), without checking the names: for maps whose names
    /// are already known to be identifiers, such as closure captures. Never allocates.
    pub(crate) fn from_arc_unchecked(values: Arc<IndexMap<Arc<str>, EvalValue>>) -> Env<'static> {
        let mut env = Env::new();
        env.vars = values;
        env
    }

    /// Creates an owned environment that shares an existing immutable value map.
    pub fn from_arc(values: Arc<IndexMap<Arc<str>, EvalValue>>) -> Result<Env<'static>> {
        if let Some(key) = values.keys().find(|key| !is_identifier(key)) {
            return Err(Error::InvalidIdentifier { value: key.to_string() });
        }
        Ok(Env {
            parent: Parents::default(),
            local: None,
            vars: values,
            origins: EMPTY_ORIGINS.clone(),
        })
    }

    /// Takes an owned snapshot and marks every visible binding as an engine global.
    /// This is done once when installing globals, including names inherited from parents.
    pub(crate) fn into_engine_globals(self) -> Env<'static> {
        let mut globals = self.solidified();
        globals.origins = Arc::new(
            globals
                .vars
                .keys()
                .map(|name| (name.clone(), BindingOrigin::EngineGlobal))
                .collect(),
        );
        globals
    }
    /// Creates a local binding, replacing any existing binding even when the value is equal.
    pub fn insert(&mut self, key: impl Into<Arc<str>>, value: EvalValue) -> Result<()> {
        let key: Arc<str> = key.into();
        if !is_identifier(&key) {
            return Err(Error::InvalidIdentifier { value: key.to_string() });
        }
        if self.local.as_ref().is_some_and(|(name, _)| *name == key.as_ref()) {
            self.local = None;
        }
        let inner = Arc::make_mut(&mut self.vars);
        inner.insert(key.clone(), value);
        Arc::make_mut(&mut self.origins).shift_remove(key.as_ref());
        Ok(())
    }

    /// Extends this environment with values from another environment.
    pub fn extend(&mut self, values: &IndexMap<Arc<str>, EvalValue>) -> Result<()> {
        let inner = Arc::make_mut(&mut self.vars);
        let origins = Arc::make_mut(&mut self.origins);
        // Validate all keys before inserting any values.
        for key in values.keys() {
            if !is_identifier(key) {
                return Err(Error::InvalidIdentifier { value: key.to_string() });
            }
        }
        for (key, value) in values {
            inner.insert(key.clone(), value.clone());
            origins.shift_remove(key.as_ref());
        }
        if self.local.as_ref().is_some_and(|(name, _)| values.contains_key(*name)) {
            self.local = None;
        }
        Ok(())
    }

    /// Returns the value bound to `key`, or `None` when the name is undefined.
    pub fn get(&self, key: &str) -> Option<&EvalValue> {
        self.get_binding(key).map(|(value, _)| value)
    }

    /// Resolves the value and its origin together using the same lookup precedence.
    pub(crate) fn get_binding(&self, key: &str) -> Option<(&EvalValue, BindingOrigin)> {
        if let Some((name, value)) = &self.local {
            if *name == key {
                return Some((value, BindingOrigin::Local));
            }
        }
        if let Some(value) = self.vars.get(key) {
            let origin = self
                .origins
                .get(key)
                .copied()
                .unwrap_or(BindingOrigin::Local);
            Some((value, origin))
        } else {
            self.parent
                .iter()
                .find_map(|parent| parent.get_binding(key))
        }
    }

    /// Lists visible names for an unknown-variable diagnostic.
    pub(crate) fn visible_names_for_error(&self) -> String {
        let solidified = self.visible_names_for_error_inner();
        let total = solidified.len();
        let mut names = solidified.iter()
            .take(24)
            .map(|name| format!("`{name}`"))
            .collect::<Vec<_>>();
        if total > names.len() {
            names.push(format!("… and {} more", total - names.len()));
        }
        if names.is_empty() {
            "none".to_owned()
        } else {
            names.join(", ")
        }
    }
    /// Collects every name visible from this scope (its own and its parents'), skipping the
    /// built-in global table so that "unknown variable" errors list the names the user defined.
    pub(crate) fn visible_names_for_error_inner(&self) -> HashSet<String> {
        let mut set = HashSet::new();
        if let Some((name, _)) = &self.local {
            set.insert(name.to_string());
        }
        if !Arc::ptr_eq(&self.vars, &GLOBAL_ENV.vars) {
            for key in self.vars.keys() {
                set.insert(key.to_string());
            }
        }
        for parent in self.parent.iter() {
            set.extend(parent.visible_names_for_error_inner());
        }
        set
    }

    /// Returns a cloned environment extended with `other`.
    ///
    /// Bindings from `other` override names already present in `self`.
    pub fn merged<'b: 'a>(&'a self, other: &'b Env<'a>) -> Env<'a> {
        let mut merged = Env::new();
        merged.parent = Parents::from_slice(&[other, self]);
        merged
    }

    /// Returns a new environment with all parent environments merged together
    pub fn merge(parents: &[&'a Env<'a>]) -> Env<'a> {
        let mut merged = Env::new();
        for parent in parents.iter().rev() {
            merged.parent.push(parent);
        }
        merged
    }

    /// Add a parent environment to the chain of lookups. This is useful for temporary overrides without cloning the entire environment.
    ///
    pub fn with_parent<'b>(mut self, other: &'b Env<'b>) -> Env<'a>
    where
        'b: 'a,
    {
        self.parent.push(other);
        self
    }
    /// Flattens parent environments while preserving each visible binding's origin.
    pub fn solidified(&self) -> Env<'static> {
        let own = Env {
            parent: Parents::default(),
            local: None,
            vars: self.vars.clone(),
            origins: self.origins.clone(),
        };
        let mut solidified = if self.parent.is_empty() {
            own
        } else {
            let mut solidified = Env::new();
            for parent in self.parent.iter().rev() {
                solidified = solidified.expand(parent.solidified());
            }
            solidified.expand(own)
        };
        if let Some((name, value)) = &self.local {
            // can discard the result as frame names are valid identifiers.
            let _ = solidified.insert(*name, value.clone());
        }
        solidified
    }

    /// Merges another environment into this one, overriding existing bindings with those from the other environment.
    pub fn expand<'b: 'a>(mut self, other: Env<'b>) -> Env<'a> {
        let mut parents = Parents::default();
        for parent in other.parent.iter().chain(self.parent.iter()) {
            parents.push(parent);
        }
        self.parent = parents;
        let inner = Arc::make_mut(&mut self.vars);
        let origins = Arc::make_mut(&mut self.origins);
        for (key, value) in other.vars.iter() {
            inner.insert(key.clone(), value.clone());
            if let Some(origin) = other.origins.get(key.as_ref()) {
                origins.insert(key.clone(), *origin);
            } else {
                origins.shift_remove(key.as_ref());
            }
        }
        self
    }

    fn iter(&self) -> EnvIterator<'_> {
        // Only used on the engine globals, which have no frame binding: `local` is not listed.
        let mut sources = vec![self.vars.iter()];
        for parent in self.parent.iter() {
            sources.push(parent.vars.iter());
        }
        EnvIterator {
            visited: BTreeSet::new(),
            sources,
        }
    }
}

struct EnvIterator<'a> {
    visited: BTreeSet<&'a str>,
    sources: Vec<indexmap::map::Iter<'a, Arc<str>, EvalValue>>,
}

impl<'a> Iterator for EnvIterator<'a> {
    type Item = (&'a Arc<str>, &'a EvalValue);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.sources.is_empty() {
                return None;
            }
            let current = &mut self.sources[0];
            if let Some((key, value)) = current.next() {
                if self.visited.insert(key.as_ref()) {
                    return Some((key, value));
                }
            } else {
                self.sources.remove(0);
            }
        }
    }
}

/// A binding pattern used by `let`, function parameters, and comprehensions.
/// The joker `_` is an ignore pattern: it consumes a value without binding a name.
/// A list may contain one `*name` or joker `*_` rest capture at each nesting level.
/// Untagged serialization keeps existing name-only saved formulas compatible.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "BindingPatternRepr", into = "BindingPatternRepr")]
pub enum BindingPattern {
    /// `_`: matches any value and binds nothing.
    Joker,
    /// `*_` inside a list pattern: skips any number of elements without binding them.
    RestJoker,
    /// A plain name: binds the whole value.
    Name(String),
    /// `[a, b, *rest]`: destructures a list, matching each element against a sub-pattern.
    List(Vec<BindingPattern>),
    /// `*name` inside a list pattern: binds the elements not matched by the others, as a list.
    Rest { rest: String },
}

/// Serialized form of [`BindingPattern`]: a plain string for a name, a list for a list
/// pattern and `{"rest": name}` for a rest capture. Jokers are stored as the names `_` and
/// `*_`, which keeps older saves (from before jokers existed) readable.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum BindingPatternRepr {
    Name(String),
    List(Vec<BindingPattern>),
    Rest{rest: String }
}

/// Restores jokers from their serialized names `_` and `*_`.
impl From<BindingPatternRepr> for BindingPattern {
    fn from(repr: BindingPatternRepr) -> Self {
        match repr {
            BindingPatternRepr::Name(name) if name == "_" => Self::Joker,
            BindingPatternRepr::Name(name) => Self::from(name),
            BindingPatternRepr::List(items) => Self::List(items),
            BindingPatternRepr::Rest { rest } if rest == "_" => Self::RestJoker,
            BindingPatternRepr::Rest { rest } => Self::Rest { rest },
        }
    }
}
/// Stores jokers under their source names `_` and `*_`.
impl From<BindingPattern> for BindingPatternRepr {
    fn from(pattern: BindingPattern) -> Self {
        match pattern {
            BindingPattern::Name(name) => Self::Name(name),
            BindingPattern::List(items) => Self::List(items),
            BindingPattern::Rest { rest } => Self::Rest { rest },
            BindingPattern::Joker => Self::Name("_".to_string()),
            BindingPattern::RestJoker => Self::Rest { rest: "_".to_string() },
        }
    }
}

/// Parses a single name: `_` is the joker, `*_` the rest joker, anything else a name.
impl From<&str> for BindingPattern {
    fn from(name: &str) -> Self {
        if name == "_" {
            return Self::Joker;
        }
        if name == "*_" {
            return Self::RestJoker;
        }
        Self::Name(name.to_owned())
    }
}
/// Same as `From<&str>`, without copying the name.
impl From<String> for BindingPattern {
    fn from(name: String) -> Self {
        if name == "_" {
            return Self::Joker;
        }
        if name == "*_" {
            return Self::RestJoker;
        }
        Self::Name(name)
    }
}
/// Same as `From<&str>`.
impl From<Arc<str>> for BindingPattern {
    fn from(name: Arc<str>) -> Self {
        if name.as_ref() == "_" {
            return Self::Joker;
        }
        if name.as_ref() == "*_" {
            return Self::RestJoker;
        }
        Self::Name(name.to_string())
    }
}
/// Writes the pattern as formula source, e.g. `[first, *rest]`.
impl std::fmt::Display for BindingPattern {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Name(name) => write!(f, "{name}"),
            Self::List(items) => write!(f, "[{}]", format_patterns(items)),
            Self::Rest { rest } => write!(f, "*{rest}"),
            Self::Joker => write!(f, "_"),
            Self::RestJoker => write!(f, "*_"),
        }
    }
}
/// Joins patterns with `", "`, as in a parameter list or a list pattern.
fn format_patterns(patterns: &[BindingPattern]) -> String {
    patterns
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}
impl BindingPattern {
    /// Adds every name this pattern binds to `names` (jokers bind none). Used to work out which
    /// variables a closure must not capture because its parameters shadow them.
    fn collect_names(&self, names: &mut IndexSet<Arc<str>>) {
        match self {
            Self::Name(name) | Self::Rest { rest: name } if name != "_" => {
                names.insert(name.as_str().into());
            }
            Self::List(items) => {
                for item in items {
                    item.collect_names(names);
                }
            }
            Self::Joker | Self::Name { .. } => {
                // Joker does not bind any name
            }
            Self::RestJoker | Self::Rest { .. } => {
                // RestJoker does not bind any name
            }
        }
    }

    /// Matches `value` against this pattern and inserts the resulting bindings into `env`.
    ///
    /// A list pattern requires a list with exactly as many elements as it has sub-patterns, or
    /// at least as many when it contains a rest capture, which then receives the elements in
    /// between (possibly none).
    ///
    /// # Errors
    ///
    /// Fails when a list pattern meets a non-list or a list of the wrong length, when a list
    /// pattern has more than one rest capture, or when a rest capture appears outside a list.
    /// Bindings made before the failure stay in `env`.
    /// Checks that `value` matches the list pattern `self` (whose elements are `patterns`)
    /// and returns how many elements its rest capture takes (0 without one).
    fn list_extra(&self, patterns: &[BindingPattern], value: &EvalValue) -> Result<usize> {
        let EvalValue::Array(values) = value else {
            bail!(Type,
                "Pattern {self} requires a list, got {}",
                value.diagnostic()
            );
        };
        let rest_count = patterns.iter()
            .filter(|pattern| matches!(pattern, Self::Rest { .. }) || matches!(pattern, Self::RestJoker))
            .count();
        if rest_count > 1 {
            bail!(InvalidArgument, "A list pattern can contain only one rest capture");
        }
        let required = patterns.len() - rest_count;
        if values.len() < required || (rest_count == 0 && values.len() != required) {
            bail!(InvalidArgument,
                "Pattern {self} requires {} {required} element(s), got {}",
                if rest_count == 1 { "at least" } else { "exactly" },
                values.len()
            );
        }
        Ok(values.len() - required)
    }

    fn bind(&self, value: EvalValue, env: &mut Env) -> Result<()> {
        match self {
            Self::Name(name) if name != "_" => {
                // can discard the result as we know the name is a valid identifier.
                let _ = env.insert(name.as_str(), value);
            }
            Self::List(patterns) => {
                let extra = self.list_extra(patterns, &value)?;
                let EvalValue::Array(values) = &value else {
                    unreachable!("list_extra accepts only lists")
                };
                let required = values.len() - extra;
                let mut index = 0;
                for pattern in patterns {
                    if let Self::RestJoker = pattern {
                        let end = index + values.len() - required;
                        index = end;
                        continue;
                    }
                    if let Self::Rest { rest: name } = pattern {
                        let end = index + values.len() - required;
                        if name != "_" {
                            // can discard the result as we know the name is a valid identifier.
                            let _ = env.insert(name.as_str(), EvalValue::Array(values[index..end].into()));
                        }
                        index = end;
                    } else {
                        pattern.bind(values[index].clone(), env)?;
                        index += 1;
                    }
                }
            }
            Self::Rest { .. } => {
                bail!(InvalidArgument, "A rest capture must belong to a list pattern");
            }
            Self::Joker | Self::Name { .. }=> {
                // Joker does not bind any value
            }
            Self::RestJoker => {
                bail!(InvalidArgument, "A rest joker must belong to a list pattern");
            }
        }
        Ok(())
    }
}

/// Declares the parsed definition of one user-defined formula function.
///
/// When `parameters` is `Some`, calls must provide at least that many arguments and each
/// leading value is bound using the corresponding name or list pattern. Every call also exposes
/// the complete argument list through `args`. The body uses ordinary formula syntax and is
/// evaluated once per call in the closure environment extended with those bindings.
#[derive(Clone, Debug, PartialEq)]
pub struct FormulaFunction {
    /// Ordered parameter patterns, or `None` when the function accepts any arity through `args`.
    pub parameters: Option<Arc<[BindingPattern]>>,
    /// Complete `${...}` formula resolved once for each call.
    pub body: Arc<Expr>,
    /// Whether the body reads `args`. Computed by [`FormulaFunction::new`], so that calls
    /// to the many functions that do not use it skip building the argument list.
    uses_args: bool,
}
/// Writes the function as formula source: `fn a, b -> body`, or `fn -> body` when it takes
/// its arguments only through `args`.
impl std::fmt::Display for FormulaFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(parameters) = &self.parameters {
            write!(f, "fn {} -> {}", format_patterns(parameters), self.body)
        } else {
            write!(f, "fn -> {}", self.body)
        }
    }
}

impl FormulaFunction {
    /// Creates a function definition from its parameter patterns and body.
    pub fn new(parameters: Option<Arc<[BindingPattern]>>, body: Arc<Expr>) -> Self {
        let mut bound = IndexSet::new();
        if let Some(parameters) = &parameters {
            for pattern in parameters.iter() {
                pattern.collect_names(&mut bound);
            }
        }
        let mut free = IndexSet::new();
        body.collect_free_variables(&bound, &mut free);
        Self {
            uses_args: free.contains("args"),
            parameters,
            body,
        }
    }

    /// Returns a new `FormulaFunction` with all joker expressions replaced by the given `replacement`.
    /// The replacement is applied recursively to the body of the function.
    fn replace_joker(&self, replacement: &Expr) -> ReplaceJokerResult<Self> {
        let new_body = match self.body.replace_joker_inner(replacement) {
            ReplaceJokerResult::Replaced(expr) => expr,
            ReplaceJokerResult::Unchanged => return ReplaceJokerResult::Unchanged,
        };
        ReplaceJokerResult::Replaced(Self::new(self.parameters.clone(), Arc::new(new_body)))
    }
}

/// Serde-friendly mirror of [`FormulaFunction`]; the body is stored as an [`ExprSerializer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormulaFunctionSerializer {
    parameters: Option<Vec<BindingPattern>>,
    body: Box<ExprSerializer>,
}
/// Copies the function's parameters and converts its body.
impl From<&FormulaFunction> for FormulaFunctionSerializer {
    fn from(function: &FormulaFunction) -> Self {
        Self {
            parameters: function
                .parameters
                .as_ref()
                .map(|params| params.to_vec()),
            body: Box::new(ExprSerializer::from(function.body.as_ref())),
        }
    }
}
/// Rebuilds the function.
///
/// # Errors
///
/// Fails when the stored body is not a valid expression (see [`ExprSerializer`]).
impl TryFrom<FormulaFunctionSerializer> for FormulaFunction {
    type Error = crate::err::Error;
    fn try_from(serializer: FormulaFunctionSerializer) -> Result<Self, Self::Error> {
        Ok(Self::new(
            serializer.parameters.map(Arc::from),
            Arc::new((*serializer.body).try_into()?),
        ))
    }
}

/// Stores a function definition together with the lexical values captured when it was created.
///
/// Only referenced local values are captured. Engine globals remain dynamic and are
/// resolved at call time.
#[derive(Clone, Debug, PartialEq)]
pub struct FormulaClosure {
    /// Parsed function definition shared with the cached formula AST.
    pub definition: FormulaFunction,
    /// Free lexical bindings copied by value when the function expression was evaluated.
    pub captures: Arc<IndexMap<Arc<str>, EvalValue>>,
}

/// Serde-friendly mirror of [`FormulaClosure`]: the definition and its captured values by name.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormulaClosureSerializer {
    definition: FormulaFunctionSerializer,
    captures: IndexMap<String, EvalValue>,
}
/// Copies the definition and every captured value.
impl From<&FormulaClosure> for FormulaClosureSerializer {
    fn from(closure: &FormulaClosure) -> Self {
        Self {
            definition: FormulaFunctionSerializer::from(&closure.definition),
            captures: closure
                .captures
                .iter()
                .map(|(key, value)| (key.to_string(), value.clone()))
                .collect(),
        }
    }
}
/// Rebuilds the closure.
///
/// # Errors
///
/// Fails when the stored definition is invalid.
impl TryFrom<FormulaClosureSerializer> for FormulaClosure {
    type Error = crate::err::Error;
    fn try_from(serializer: FormulaClosureSerializer) -> Result<Self, Self::Error> {
        Ok(Self {
            definition: serializer.definition.try_into()?,
            captures: Arc::from(
                serializer
                    .captures
                    .into_iter()
                    .map(|(key, value)| (Arc::from(key), value))
                    .collect::<IndexMap<_, _>>(),
            ),
        })
    }
}

impl FormulaClosure {
    /// Wraps a function definition that has no lexical creation environment.
    pub fn without_captures(definition: FormulaFunction) -> Self {
        Self {
            definition,
            captures: Arc::new(IndexMap::new()),
        }
    }
}
/// Writes the definition, preceded by its captures as `|name: value, ...|` when it has any.
impl std::fmt::Display for FormulaClosure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.captures.is_empty() {
            write!(f, "{}", self.definition)
        } else {
            write!(f, "|{}| {}",
                self.captures
                    .iter()
                    .map(|(key, value)| format!("{key}: {value}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                self.definition
            )
        }
    }
}

/// Signature of a built-in function.
///
/// It receives the already-evaluated arguments (for a method, the receiver comes first), the
/// engine (for randomness, limits and calling back into formulas) and the caller's
/// environment. It must be `Send + Sync` so that registries can be shared between threads.
pub type BuiltinFn = dyn Fn(&[EvalValue], &mut FormulaEngine, &Env) -> Result<EvalValue> + Send + Sync + 'static;

/// Callable formula value backed by either a lexical closure or a registered built-in.
#[derive(Clone)]
pub enum Function {
    /// A function written in the formula language, with its captured variables.
    User(FormulaClosure),
    /// A function implemented in Rust, with the name it is registered under. The name is what
    /// gets serialized and shown in errors.
    Builtin(Arc<str>, Arc<BuiltinFn>),
    /// A deserialized builtin with just the name it was registered under. Finds the associated builtin at runtime.
    Deferred(Arc<str>),
}
/// Writes `<closure source>` for user functions and `<builtin name>` for built-ins.
impl std::fmt::Display for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::User(closure) => write!(f, "<{}>", closure),
            Self::Builtin(name, _) | Self::Deferred(name) => write!(f, "<builtin {}>", name),
        }
    }
}

/// Like the derived `Debug`, except that built-ins show their name instead of a pointer.
impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::User(closure) => write!(f, "User({:?})", closure),
            Self::Builtin(name, _) | Self::Deferred(name) => write!(f, "Builtin({})", name),
        }
    }
}

/// User functions are equal when their definitions and captures are; built-ins when they
/// have the same name.
impl PartialEq for Function {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::User(left), Self::User(right)) => left == right,
            (Self::Builtin(keyl, _left), Self::Builtin(keyr, _right)) => keyl == keyr,
            (Self::Deferred(keyl), Self::Deferred(keyr)) => keyl == keyr,
            (Self::Builtin(keyl, _), Self::Deferred(keyr)) => keyl == keyr,
            (Self::Deferred(keyl), Self::Builtin(keyr, _)) => keyl == keyr,
            _ => false,
        }
    }
}

/// Serde-friendly mirror of [`Function`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FunctionSerializer {
    /// A user closure, stored in full.
    User(FormulaClosureSerializer),
    /// A built-in, stored by its registered name and looked up again when deserialized.
    Builtin(String),
}
/// Stores closures in full and built-ins by name.
impl From<&Function> for FunctionSerializer {
    fn from(function: &Function) -> Self {
        match function {
            Function::User(closure) => Self::User(FormulaClosureSerializer::from(closure)),
            Function::Builtin(name, _) => Self::Builtin(name.to_string()),
            Function::Deferred(name) => Self::Builtin(name.to_string()),
        }
    }
}
/// Rebuilds a function. A built-in is stored by name only, as [`Function::Deferred`]: it is
/// looked up in the engine's globals when it is called, and a name with no built-in fails
/// then, with [`Error::MissingBuiltin`].
///
/// # Errors
///
/// When a user function's body is not a valid expression.
impl TryFrom<FunctionSerializer> for Function {
    type Error = crate::err::Error;
    fn try_from(serializer: FunctionSerializer) -> Result<Self, Self::Error> {
        match serializer {
            FunctionSerializer::User(closure) => Ok(Self::User(closure.try_into()?)),
            FunctionSerializer::Builtin(name) => {
                Ok(Function::Deferred(Arc::from(name)))
            }
        }
    }
}

/// Parses, formats, and evaluates formulas with deterministic random support.
pub struct FormulaEngine {
    /// Source of every random number (`dice`, `random`, `shuffle`, ...). Seeded from
    /// [`FormulaEngine::new`], so a fixed seed replays the same rolls.
    rng: ChaCha8Rng,
    /// Engine globals: the built-ins plus anything set with [`FormulaEngine::with_globals`].
    /// Every evaluation uses them as the outermost scope.
    globals: Env<'static>,
    /// Names of the functions currently being called, innermost last. Used to enforce
    /// `max_rec` and to show the call chain in recursion errors.
    call_stack: Vec<CallName>,
    /// Maximum depth of nested function calls. See [`FormulaEngine::with_max_rec`].
    max_rec: usize,
    /// Names that closures never capture. See [`FormulaEngine::with_capture_ignore`].
    capture_ignore: Arc<[Arc<str>]>,
    /// Memory limit of one top-level evaluation, in bytes; `None` disables it.
    /// See [`FormulaEngine::with_max_alloc`].
    max_alloc: Option<usize>,
    /// Cumulative accounting only: bytes charged since the outermost evaluation started.
    /// Unused while a [`TrackingAllocator`](crate::TrackingAllocator) measures live memory.
    alloc_used: usize,
    /// Live accounting only: the thread's live-byte count when the outermost evaluation
    /// started. `None` when the tracking allocator is not installed.
    alloc_base: Option<isize>,
    /// Step limit of one top-level evaluation; `None` disables it.
    /// See [`FormulaEngine::with_max_steps`].
    max_steps: Option<u64>,
    /// Steps taken since the outermost evaluation started.
    steps: u64,
    /// Nesting of evaluations and calls. Both budgets reset when it rises from zero, so a
    /// function called from inside an evaluation shares the caller's budgets.
    scope_depth: usize,
    /// Whether allocations are allowed by the engine.
    allow_alloc: bool,
}

impl FormulaEngine {
    /// Default memory limit of one top-level evaluation: 128 MiB.
    pub const DEFAULT_MAX_ALLOC: usize = 128 * 1024 * 1024;

    /// Default step limit of one top-level evaluation: ten million steps, well under a
    /// second of work on a desktop machine.
    pub const DEFAULT_MAX_STEPS: u64 = 10_000_000;

    /// Default maximum active call depth shared by built-in and user-defined functions.
    pub const DEFAULT_MAX_REC: usize = 32;

    /// Creates a formula engine with deterministic randomness when `seed` is supplied.
    ///
    /// Parsed expressions are cached by normalized source text for reuse.
    pub fn new(seed: Option<u64>) -> Self {
        let rng = match seed {
            Some(seed) => ChaCha8Rng::seed_from_u64(seed),
            None => ChaCha8Rng::from_rng(&mut rand::rng()),
        };
        Self {
            rng,
            globals: GLOBAL_ENV.clone().into_engine_globals(),
            call_stack: Vec::with_capacity(Self::DEFAULT_MAX_REC),
            max_rec: Self::DEFAULT_MAX_REC,
            capture_ignore: Arc::new([]),
            max_alloc: None,
            alloc_used: 0,
            alloc_base: None,
            max_steps: None,
            steps: 0,
            scope_depth: 0,
            allow_alloc: true,
        }
    }

    /// Replaces engine globals with a snapshot of every visible binding in `globals`.
    /// These bindings remain dynamic in closures unless a local binding shadows them.
    pub fn with_globals(
        self,
        globals: Env<'static>,
    ) -> Self {
        Self {
            globals: globals.into_engine_globals(),
            ..self
        }
    }
    /// Sets the maximum active call depth shared by built-in and user-defined functions.
    /// The default is 32.
    pub fn with_max_rec(mut self, max_rec: usize) -> Self {
        self.max_rec = max_rec;
        self.call_stack.reserve(self.max_rec.saturating_sub(self.call_stack.capacity()));
        self
    }
    /// Returns the maximum active call depth shared by built-in and user-defined functions.
    pub fn get_max_rec(&self) -> usize {
        self.max_rec
    }
    /// Sets whether allocations are allowed by the engine.
    /// The default is `true`.
    pub fn with_allow_alloc(mut self, allow_alloc: bool) -> Self {
        self.allow_alloc = allow_alloc;
        self
    }

    /// Sets the memory limit, in bytes, of one top-level evaluation, or disables it
    /// with `None`. There is no limit by default; [`DEFAULT_MAX_ALLOC`](Self::DEFAULT_MAX_ALLOC)
    /// (128 MiB) is a reasonable one for formulas written by users.
    ///
    /// ```
    /// # use formulas::FormulaEngine;
    /// let limited = FormulaEngine::new(None).with_max_alloc(16 * 1024 * 1024);
    /// let unlimited = FormulaEngine::new(None).with_max_alloc(None);
    /// ```
    ///
    /// Every operation whose result can be larger than its inputs (literals, comprehensions,
    /// `range`, `genlist`, concatenation, repetition, conversion to text, ...) works out the
    /// size of what it is about to build and checks it against the limit *before*
    /// allocating. Past the limit, it fails with [`Error::AllocationLimit`] instead of
    /// exhausting the host's memory.
    ///
    /// How memory is counted depends on the host:
    ///
    /// - With [`TrackingAllocator`](crate::TrackingAllocator) installed as the global
    ///   allocator, the limit applies to **live** memory: what the evaluation's thread holds
    ///   now minus what it held when the evaluation started. Freed memory no longer counts.
    /// - Otherwise the limit is **cumulative**: every size checked is added up and nothing
    ///   is refunded, which also roughly bounds the total work of an evaluation.
    ///
    /// Disabling the limit does not make evaluation infallible: allocations are still
    /// reserved with `try_reserve`, so a request the system refuses becomes
    /// [`Error::AllocationFailed`] instead of aborting the process. (Operating systems that
    /// overcommit memory may accept requests they cannot honour, which is what the limit is
    /// for.)
    ///
    /// The budget resets at the start of each outermost [`evaluate`](Self::evaluate),
    /// [`evalexpr`](Self::evalexpr), [`format`](Self::format) or function call.
    pub fn with_max_alloc(mut self, max_alloc: impl Into<Option<usize>>) -> Self {
        self.max_alloc = max_alloc.into();
        self
    }
    /// Returns the memory limit, in bytes, of one top-level evaluation (`None` if disabled).
    pub fn get_max_alloc(&self) -> Option<usize> {
        self.max_alloc
    }
    /// Returns the memory, in bytes, that the current (or last) top-level evaluation is
    /// using, measured the same way as the limit: live bytes with the tracking allocator,
    /// bytes charged so far without it.
    pub fn allocated(&self) -> usize {
        match (self.alloc_base, crate::tracking::live_bytes()) {
            // Freeing memory that existed before the evaluation can push the live count
            // below the starting point; that is not negative usage, just zero.
            (Some(base), Some(now)) => now.saturating_sub(base).max(0) as usize,
            _ => self.alloc_used,
        }
    }

    /// Sets the step limit of one top-level evaluation, or disables it with `None`.
    /// There is no limit by default; [`DEFAULT_MAX_STEPS`](Self::DEFAULT_MAX_STEPS) is a
    /// reasonable one for formulas written by users.
    ///
    /// ```
    /// # use formulas::FormulaEngine;
    /// let limited = FormulaEngine::new(None).with_max_steps(1_000_000);
    /// let unlimited = FormulaEngine::new(None).with_max_steps(None);
    /// ```
    ///
    /// The memory limit cannot stop a formula that runs for a long time in little memory,
    /// for example deep recursion that branches at every level, or (with the tracking
    /// allocator) a fold that keeps replacing one value with another. The step limit does:
    /// evaluating any expression node costs one step, entering any function costs one, and
    /// a builtin that loops internally (like rolling dice) costs one per iteration. Past
    /// the limit, evaluation fails with [`Error::StepLimit`].
    ///
    /// Like the memory limit, the count resets at the start of each outermost evaluation.
    ///
    /// Known gap: work done inside a single builtin over an existing value is not counted
    /// element by element. Comparing two deeply nested values that share their contents,
    /// for example, can take long without taking steps. Such values are bounded by the
    /// memory limit only when something copies them.
    pub fn with_max_steps(mut self, max_steps: impl Into<Option<u64>>) -> Self {
        self.max_steps = max_steps.into();
        self
    }
    /// Returns the step limit of one top-level evaluation (`None` if disabled).
    pub fn get_max_steps(&self) -> Option<u64> {
        self.max_steps
    }
    /// Returns the steps taken by the current (or last) top-level evaluation.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Runs `operation` as part of the current evaluation, starting fresh budgets when no
    /// evaluation is in progress.
    fn scoped<T>(&mut self, operation: impl FnOnce(&mut Self) -> T) -> T {
        if self.scope_depth == 0 {
            self.alloc_used = 0;
            self.steps = 0;
            // Reading the live count is cheap, but only worth doing when it will be used.
            self.alloc_base = if self.max_alloc.is_some() {
                crate::tracking::live_bytes()
            } else {
                None
            };
        }
        self.scope_depth += 1;
        // Errors are built far from the engine (in `EvalValue` methods, in builtins): they
        // learn that allocations are forbidden from this thread-local flag.
        let previous = crate::err::set_alloc_forbidden(!self.allow_alloc);
        let result = operation(self);
        crate::err::set_alloc_forbidden(previous);
        self.scope_depth -= 1;
        result
    }

    /// Checks that `bytes` more can be allocated within the evaluation's memory limit.
    ///
    /// Host builtins that build large values should call this (or
    /// [`try_vec`](Self::try_vec)) with the size they are about to allocate, before
    /// allocating it. With the limit disabled this always succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationLimit`] when the allocation would exceed the limit;
    /// nothing is charged then.
    pub fn charge_alloc(&mut self, bytes: usize) -> Result<()> {
        let Some(limit) = self.max_alloc else {
            return Ok(());
        };
        let used = self.allocated();
        if used.checked_add(bytes).is_none_or(|total| total > limit) {
            return Err(Error::AllocationLimit { requested: bytes, used, limit });
        }
        // In live mode the allocation itself will raise the measured usage once it
        // happens, so there is nothing to record. In cumulative mode the charge *is*
        // the record.
        if self.alloc_base.is_none() {
            self.alloc_used = used + bytes;
        }
        Ok(())
    }

    /// Counts `count` steps of work against the evaluation's step limit.
    ///
    /// Host builtins that loop many times without evaluating formula code should call
    /// this, for example once per element processed. With the limit disabled this always
    /// succeeds (the count is still kept for [`steps`](Self::steps)).
    ///
    /// # Errors
    ///
    /// Returns [`Error::StepLimit`] once the evaluation has taken more steps than allowed.
    pub fn charge_steps(&mut self, count: u64) -> Result<()> {
        self.steps = self.steps.saturating_add(count);
        match self.max_steps {
            Some(limit) if self.steps > limit => Err(Error::StepLimit { limit }),
            _ => Ok(()),
        }
    }

    /// Checks `count` values of type `T` against the memory limit.
    fn charge_items<T>(&mut self, count: usize) -> Result<()> {
        // An overflowing size can never fit, so treat it as "everything".
        let bytes = count.checked_mul(size_of::<T>().max(1)).unwrap_or(usize::MAX);
        self.charge_alloc(bytes)
    }

    /// Returns an empty vector with room for `capacity` values, checked against the
    /// memory limit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationLimit`] when over the limit, or [`Error::AllocationFailed`]
    /// when the system allocator refuses the reservation (this can happen even with the
    /// limit disabled).
    pub fn try_vec<T>(&mut self, capacity: usize) -> Result<Vec<T>> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to allocate a vector when allocations are not allowed")));
        }
        self.charge_items::<T>(capacity)?;
        let mut values = Vec::new();
        values.try_reserve_exact(capacity).map_err(|_| Error::AllocationFailed {
            requested: capacity.saturating_mul(size_of::<T>()),
        })?;
        Ok(values)
    }

    /// Returns an empty string with room for `capacity` bytes, checked against the limit.
    fn try_string(&mut self, capacity: usize) -> Result<String> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to allocate a string when allocations are not allowed")));
        }
        self.charge_alloc(capacity)?;
        let mut text = String::new();
        text.try_reserve_exact(capacity)
            .map_err(|_| Error::AllocationFailed { requested: capacity })?;
        Ok(text)
    }

    /// Returns an empty dictionary with room for `capacity` entries, checked against the limit.
    fn try_map(&mut self, capacity: usize) -> Result<IndexMap<EvalKey, EvalValue>> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to allocate a map when allocations are not allowed")));
        }
        // IndexMap stores each entry with its hash, hence the extra u64.
        self.charge_items::<(EvalKey, EvalValue, u64)>(capacity)?;
        let mut map = IndexMap::new();
        map.try_reserve_exact(capacity).map_err(|_| Error::AllocationFailed {
            requested: capacity.saturating_mul(size_of::<(EvalKey, EvalValue, u64)>()),
        })?;
        Ok(map)
    }

    /// Checks one more element pushed into a growing vector, then reserves room for it.
    fn grow<T>(&mut self, values: &mut Vec<T>) -> Result<()> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to grow a vector when allocations are not allowed")));
        }
        self.charge_items::<T>(1)?;
        values.try_reserve(1).map_err(|_| Error::AllocationFailed {
            requested: values.len().saturating_add(1).saturating_mul(size_of::<T>()),
        })
    }

    /// Checks the text that converting `value` to a string would produce against the
    /// memory limit, and returns its estimated length.
    ///
    /// Values share their contents, so a small value can stand for an enormous text.
    /// The walk stops as soon as the estimate exceeds what is left under the limit, so it
    /// never does more work than the text it guards against. With the limit disabled
    /// the walk is still bounded, by the largest string Rust can allocate.
    fn charge_text(&mut self, value: &EvalValue) -> Result<usize> {
        let remaining = match self.max_alloc {
            Some(limit) => limit.saturating_sub(self.allocated()),
            None => isize::MAX as usize,
        };
        let estimate = text_size_bound(value, remaining.saturating_add(1));
        self.charge_alloc(estimate)?;
        Ok(estimate)
    }

    /// Sets the list of variable names to ignore when capturing the environment for closures.
    pub fn with_capture_ignore(
        self,
        capture_ignore: Arc<[Arc<str>]>,
    ) -> Self {
        Self {
            capture_ignore,
            ..self
        }
    }

    /// Bounds nested function calls and restores the stack after success or an engine error.
    fn with_call_frame(
        &mut self,
        name: CallName,
        operation: impl FnOnce(&mut Self) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        self.scoped(|engine| engine.with_call_frame_inner(name, operation))
    }

    /// The body of [`with_call_frame`](Self::with_call_frame), run inside the evaluation scope.
    /// Counts one step, refuses the call past `max_rec`, and pushes `name` on the call stack for
    /// the duration of `operation`.
    fn with_call_frame_inner(
        &mut self,
        name: CallName,
        operation: impl FnOnce(&mut Self) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        // Entering a function is a step of its own, so that calls which do no other
        // work (an empty body, a cheap builtin) still count.
        self.charge_steps(1)?;
        if self.call_stack.len() >= self.max_rec {
            // Describing the chain allocates: leave it out when that is forbidden.
            let call_chain = if self.allow_alloc {
                self.call_stack
                    .iter()
                    .chain(std::iter::once(&name))
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" -> ")
            } else {
                String::new()
            };
            return Err(Error::RecursionLimit {
                limit: self.max_rec,
                call_chain,
            });
        }

        self.call_stack.push(name);
        // Do not propagate with `?` here: failed calls must also release their frame.
        let result = operation(self);
        self.call_stack.pop();
        result
    }
    /// Returns a pseudorandom floating-point percentage in the half-open range `0.0..100.0`.
    pub fn random_percent(&mut self) -> f64 {
        self.rng.random_range(0.0..=100.0)
    }
    /// Returns a pseudorandom d20 result in the inclusive range `1..=20`.
    pub fn d20(&mut self) -> i64 {
        self.rng.random_range(1..=20)
    }
    /// Parses `expression` and evaluates it against `env`.
    ///
    /// An optional outer `${...}` wrapper is stripped before parsing.
    ///
    /// # Errors
    ///
    /// Returns contextual tokenizer, parser, lookup, type, arithmetic, or evaluation errors.
    pub fn evaluate(&mut self, expression: &str, env: &Env) -> Result<EvalValue> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to compile a formula when allocations are not allowed")));
        }
        self.scoped(|engine| engine.evaluate_inner(expression, env))
    }

    /// The body of [`evaluate`](Self::evaluate), run inside the evaluation scope.
    ///
    /// Strips an outer `${...}` and the `$` sigils of `$name` variables, then parses the text
    /// and evaluates it with the engine globals as the outermost
    /// scope. Errors are wrapped with the formula's source text for context.
    fn evaluate_inner(&mut self, expression: &str, env: &Env) -> Result<EvalValue> {
        let expression = full_formula(expression).unwrap_or(expression);
        let expression = strip_formula_dollars(expression);
        let tokens = Tokenizer::new(&expression)
            .tokenize()
            .with_context(|| format!("Lexical error in formula '{expression}'"))?;
        let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expression}'"))?;
    
        
        let globals = self.globals.clone();
        let env = env.clone().with_parent(&globals);
        return self
            .evaluate_ast(&ast, &env)
            .with_context(|| format!("Error in formula '{expression}'"));
    }
    /// Resolves one [`EvalValue`] against `env`.
    ///
    /// A string consisting entirely of `${...}` preserves the evaluated type; other strings are formatted as text. Non-string values are cloned unchanged. Formula-looking strings produced by evaluation are not recursively resolved.
    ///
    /// # Errors
    ///
    /// Propagates formatting or formula evaluation errors.
    pub fn resolve(&mut self, value: &EvalValue, env: &Env) -> Result<EvalValue> {
        match value {
            EvalValue::String(text) => {
                if let Some(expression) = fully_wrapped_formula(text) {
                    self.evaluate(expression, env)
                } else {
                    Ok(EvalValue::String(self.format(text.clone(), env)?))
                }
            }
            _ => Ok(value.clone()),
        }
    }
    /// Resolves `value` once and converts the result to an integer.
    ///
    /// # Errors
    ///
    /// Returns an error when formula evaluation fails or the resolved value is not integer-compatible.
    pub fn resolve_int(&mut self, value: &EvalValue, env: &Env) -> Result<i64> {
        let resolved = self
            .resolve(value, env)
            .context("Cannot resolve the value expected to be an integer")?;
        resolved
            .to_i64()
            .with_context(|| format!("Resolution produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` once and converts the result to a floating-point number.
    ///
    /// # Errors
    ///
    /// Returns an error when formula evaluation fails or the resolved value is not numeric.
    pub fn resolve_float(&mut self, value: &EvalValue, env: &Env) -> Result<f64> {
        let resolved = self
            .resolve(value, env)
            .context("Cannot resolve the value expected to be a number")?;
        resolved
            .to_f64()
            .with_context(|| format!("Resolution produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` once and returns its formula-language truthiness.
    ///
    /// # Errors
    ///
    /// Propagates formula evaluation errors.
    pub fn resolve_bool(&mut self, value: &EvalValue, env: &Env) -> Result<bool> {
        let resolved = self.resolve(value, env)?;
        Ok(resolved.truthy())
    }
    /// Expands `${...}` expressions and `$variable` substitutions embedded in display text.
    ///
    /// Each discovered expression is evaluated once; formula-looking text produced by an expression is not recursively expanded during the same call.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed substitutions or formula evaluation failures.
    pub fn format(&mut self, text: Arc<str>, env: &Env) -> Result<Arc<str>> {
        self.scoped(|engine| engine.format_inner(text, env))
    }

    /// The body of [`format`](Self::format), run inside the evaluation scope.
    ///
    /// Scans `text` once, left to right:
    /// - `$$` becomes a literal `$`;
    /// - `${expression}` is evaluated and replaced by the result's [`Display`](std::fmt::Display)
    ///   form, so strings appear in double quotes (use `fmt` or [`EvalValue::display`] for bare
    ///   text);
    /// - `$name` is replaced by the variable's `Display` form, or by the type name when `name` is
    ///   a type; an unknown name is left as written;
    /// - an unterminated `${` and a lone `$` are copied unchanged.
    ///
    /// Returns the original `Arc` when nothing was substituted, so plain text costs no allocation.
    fn format_inner(&mut self, text: Arc<str>, env: &Env) -> Result<Arc<str>> {
        let chars: Vec<char> = text.chars().collect();
        let mut output = String::new();
        let mut index = 0;

        let globals = self.globals.clone();
        let env = &env.clone().with_parent(&globals);

        while index < chars.len() {
            if chars[index] != '$' {
                output.push(chars[index]);
                index += 1;
                continue;
            }

            if chars.get(index + 1) == Some(&'$') {
                output.push('$');
                index += 2;
                continue;
            }

            if chars.get(index + 1) == Some(&'{') {
                let Some(end) = find_formula_end(&chars, index + 2) else {
                    output.push('$');
                    index += 1;
                    continue;
                };
                let expression: String = chars[index + 2..end].iter().collect();
                let value = self.evaluate(&expression, env)?;
                self.charge_text(&value)?;
                let text = value.display_raw();
                output.try_reserve(text.len()).map_err(|_| Error::AllocationFailed {
                    requested: output.len().saturating_add(text.len()),
                })?;
                output.push_str(&text);
                index = end + 1;
                continue;
            }

            let mut end = index + 1;
            while end < chars.len() && is_word(chars[end]) {
                end += 1;
            }
            if end == index + 1 {
                output.push('$');
                index += 1;
                continue;
            }

            let name: String = chars[index + 1..end].iter().collect();
            if name == "_" {
                return Err(Error::InvalidJoker);
            }
            if let Some(value_type) = EvalType::from_name(&name) {
                output.push_str(&value_type.to_string());
            } else if let Some(value) = env.get(&name) {
                output.push_str(&value.display_raw());
            } else {
                output.push('$');
                output.push_str(&name);
            }
            index = end;
        }

        if output == text.as_ref() {
            return Ok(text);
        }
        Ok(Arc::from(output))
    }
    /// Turns `value` into user-facing text: a function is first called with no arguments
    /// (see [`resolve_formula`](Self::resolve_formula)), then the result is rendered with
    /// [`EvalValue::display`], so strings appear without quotes.
    ///
    /// # Errors
    ///
    /// Propagates errors from calling the function.
    pub fn fmt_value(&mut self, value: &EvalValue, env: &Env) -> Result<Arc<str>> {
        Ok(self.resolve_formula(value, env)?.display_raw().into())
    }
    /// Evaluates a stored formula: a function value is called with no arguments and its
    /// result returned; any other value is returned unchanged.
    ///
    /// This is how a host stores a formula as a value (for example `fn -> 2d6 + bonus`) and
    /// evaluates it later. Unlike [`resolve`](Self::resolve), strings are *not* evaluated.
    ///
    /// # Errors
    ///
    /// Propagates errors from calling the function.
    pub fn resolve_formula(&mut self, value: &EvalValue, env: &Env) -> Result<EvalValue> {
        match value {
            EvalValue::Func(_) => {
                let globals = self.globals.clone();
                let env = env.clone().with_parent(&globals);
                value.clone().call(&[], self, &env)
            },
            _ => Ok(value.clone()),
        }
    }
    /// Resolves `value` with [`resolve_formula`](Self::resolve_formula) and converts the
    /// result to an integer with [`EvalValue::to_i64`] (floats are truncated; booleans and
    /// numeric strings are accepted).
    ///
    /// # Errors
    ///
    /// Fails when calling the function fails or the result is not integer-compatible.
    pub fn resolve_formula_int(&mut self, value: &EvalValue, env: &Env) -> Result<i64> {
        let resolved = self
            .resolve_formula(value, env)
            .context("Cannot evaluate the formula expected to produce an integer")?;
        resolved
            .to_i64()
            .with_context(|| format!("The formula produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` with [`resolve_formula`](Self::resolve_formula) and converts the result
    /// to a float with [`EvalValue::to_f64`] (integers, booleans and numeric strings are
    /// accepted).
    ///
    /// # Errors
    ///
    /// Fails when calling the function fails or the result is not numeric.
    pub fn resolve_formula_float(&mut self, value: &EvalValue, env: &Env) -> Result<f64> {
        let resolved = self
            .resolve_formula(value, env)
            .context("Cannot evaluate the formula expected to produce a number")?;
        resolved
            .to_f64()
            .with_context(|| format!("The formula produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` with [`resolve_formula`](Self::resolve_formula) and returns the result's
    /// truthiness.
    ///
    /// # Errors
    ///
    /// Propagates errors from calling the function.
    pub fn resolve_formula_bool(&mut self, value: &EvalValue, env: &Env) -> Result<bool> {
        Ok(self.resolve_formula(value, env)?.truthy())
    }

    /// Creates a lexical closure by copying only the free values used by its body.
    ///
    /// Engine globals stay dynamic. Local bindings are captured even when their
    /// values equal a global; capture depends on the binding's origin, never value equality.
    fn close_function(&self, function: &FormulaFunction, env: &Env) -> FormulaClosure {
        let mut captures = IndexMap::new();
        for name in function.free_variables() {
            let Some((value, origin)) = env.get_binding(name.as_ref()) else {
                // An unresolved free name may be supplied dynamically by the call environment.
                continue;
            };
            if self.capture_ignore.contains(&name) {
                // Skip capturing this variable as it is in the ignore list.
                continue;
            }
            match origin {
                BindingOrigin::EngineGlobal => {}
                BindingOrigin::Local => {
                    captures.insert(name, value.clone());
                }
            }
        }
        FormulaClosure {
            definition: function.clone(),
            captures: Arc::new(captures),
        }
    }

    /// Evaluates one parsed expression against the supplied environment.
    fn evaluate_ast(&mut self, expression: &Expr, env: &Env) -> Result<EvalValue> {
        // Every node visited is one step. All formula code goes through here, so loops,
        // comprehensions and recursion are all bounded by the step limit.
        self.charge_steps(1)?;
        match expression {
            Expr::Literal(value) => Ok(value.clone()),
            Expr::Variable(jkr) if jkr.as_ref() == "_" => Err(Error::InvalidJoker),
            Expr::Variable(name) if EvalType::from_name(name).is_some() => {
                Ok(EvalValue::Type(EvalType::from_name(name).unwrap()))
            }
            Expr::Variable(name) => env
                .get(name)
                .cloned()
                .ok_or_else(|| {
                    Error::UnknownVariable {
                        name: name.clone(),
                        // Listing the visible names allocates: leave them out when forbidden.
                        available: if crate::err::alloc_forbidden() {
                            String::new()
                        } else {
                            env.visible_names_for_error()
                        },
                    }
                }),
            Expr::Let { bindings, body } => self.eval_let(bindings, body, env),
            Expr::Array(values) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use array when allocations are not allowed")));
                }
                let mut array = self.try_vec(values.len())?;
                for (index, value) in values.iter().enumerate() {
                    array.push(
                        self.evaluate_ast(value, env)
                            .with_context(|| format!("Evaluating list element {index}"))?,
                    );
                }
                Ok(EvalValue::Array(array.into()))
            }
            Expr::Object(entries) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use object when allocations are not allowed")));
                }
                let mut values = self.try_map(entries.len())?;
                for (index, (key, value)) in entries.iter().enumerate() {
                    let key = self
                        .evaluate_ast(key, env)
                        .with_context(|| format!("Evaluating dictionary key {index}"))?;
                    /*
                    let key = match key {
                        EvalValue::String(key) => key,
                        other => bail!(Type,
                            "Dictionary key {index} is {}: a key must be a string",
                            other.diagnostic()
                        ),
                    };
                    */
                    let resolved = self
                        .evaluate_ast(value, env)
                        .with_context(|| format!("Evaluating the value associated with key `{key}`"))?;
                    values.insert(EvalKey(key), resolved);
                }
                Ok(EvalValue::Object(Arc::from(values)))
            }
            Expr::ListComprehension {
                value,
                comprehension,
            } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use list comprehension when allocations are not allowed")));
                }
                let bindings = self.comprehension_bindings(comprehension, env)?;
                let mut values = Vec::new();
                for local_env in bindings {
                    if let Some(filter) = &comprehension.filter {
                        if !self.evaluate_ast(filter, &local_env)?.truthy() {
                            continue;
                        }
                    }
                    let value = self.evaluate_ast(value, &local_env)?;
                    self.grow(&mut values)?;
                    values.push(value);
                }
                Ok(EvalValue::Array(Arc::from(values)))
            }
            Expr::ObjectComprehension {
                key,
                value,
                comprehension,
            } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use object comprehension when allocations are not allowed")));
                }
                let bindings = self.comprehension_bindings(comprehension, env)?;
                let mut values = IndexMap::new();
                for local_env in bindings {
                    if let Some(filter) = &comprehension.filter {
                        if !self.evaluate_ast(filter, &local_env)?.truthy() {
                            continue;
                        }
                    }
                    /*
                    let resolved_key = match self.evaluate_ast(key, &local_env)? {
                        EvalValue::String(key) => key,
                        other => bail!(Type,
                            "The comprehension produced key {}: a dictionary key must be a string",
                            other.diagnostic()
                        ),
                    };
                    */
                    let resolved_key = EvalKey(self.evaluate_ast(key, &local_env)?);
                    let resolved = self.evaluate_ast(value, &local_env)?;
                    self.charge_items::<(EvalKey, EvalValue, u64)>(1)?;
                    values.try_reserve(1).map_err(|_| Error::AllocationFailed {
                        requested: values.len().saturating_add(1)
                            .saturating_mul(size_of::<(EvalKey, EvalValue, u64)>()),
                    })?;
                    values.insert(resolved_key, resolved);
                }
                Ok(EvalValue::Object(Arc::from(values)))
            }
            Expr::Unary(operator, value) => {
                let value = self.evaluate_ast(value, env)?;
                match operator {
                    UnaryOperator::Positive => match value {
                        EvalValue::Int(_) | EvalValue::Float(_) => Ok(value),
                        other => bail!(Type,
                            "Cannot apply unary operator + to {}: a number is required",
                            other.diagnostic()
                        ),
                    },
                    UnaryOperator::Negative => match value {
                        EvalValue::Int(value) => Ok(EvalValue::Int(value.checked_neg().ok_or_else(|| Error::Overflow("Overflow in integer negation".into()))?)),
                        EvalValue::Float(value) => Ok(EvalValue::Float(-value)),
                        other => bail!(Type,
                            "Cannot apply unary operator - to {}: a number is required",
                            other.diagnostic()
                        ),
                    },
                    UnaryOperator::Not => Ok(EvalValue::Bool(!value.truthy())),
                    UnaryOperator::BitwiseNot => match value {
                        EvalValue::Int(value) => Ok(EvalValue::Int(!value)),
                        EvalValue::Bool(value) => Ok(EvalValue::Int(!(value as i64))),
                        other => bail!(Type,
                            "Cannot apply unary operator ~ to {}: an integer is required",
                            other.diagnostic()
                        ),
                    },
                }
            }
            Expr::Binary(left, BinaryOperator::And, right) => {
                let left = self.evaluate_ast(left, env)?;
                if left.truthy() {
                    self.evaluate_ast(right, env)
                } else {
                    Ok(left)
                }
            }
            Expr::Binary(left, BinaryOperator::Or, right) => {
                let left = self.evaluate_ast(left, env)?;
                if left.truthy() {
                    Ok(left)
                } else {
                    self.evaluate_ast(right, env)
                }
            }
            Expr::Binary(left, BinaryOperator::Coalesce, right) => {
                let left = self.evaluate_ast(left, env)?;
                if matches!(left, EvalValue::Null) {
                    self.evaluate_ast(right, env)
                } else {
                    Ok(left)
                }
            }
            Expr::Binary(left, operator, right) => {
                let left = self.evaluate_ast(left, env)?;
                let right = self.evaluate_ast(right, env)?;
                self.charge_binary(operator, &left, &right)?;
                evaluate_binary(operator, left, right, self)
            }
            Expr::CompareChain(first, comparisons) => {
                let mut left = self.evaluate_ast(first, env)?;
                for (operator, right_expression) in comparisons.iter() {
                    let right = self.evaluate_ast(right_expression, env)?;
                    let result = evaluate_binary(operator, left.clone(), right.clone(), self)?;
                    if !result.truthy() {
                        return Ok(EvalValue::Bool(false));
                    }
                    left = right;
                }
                Ok(EvalValue::Bool(true))
            }
            Expr::Ternary {
                then_expression,
                condition,
                else_expression,
            } => {
                if self.evaluate_ast(condition, env)?.truthy() {
                    self.evaluate_ast(then_expression, env)
                } else {
                    self.evaluate_ast(else_expression, env)
                }
            }
            Expr::Function(_) if !self.allow_alloc => Err(Error::ForbiddenAllocation(Some(
                "Attempted to create a function when allocations are not allowed",
            ))),
            Expr::Function(function) => {
                Ok(EvalValue::Func(Arc::new(Function::User(
                    self.close_function(function, env),
                ))))
            }
            Expr::Call(callee, arguments) => {
                // A method call also passes its receiver: keep room for it.
                if !self.allow_alloc && arguments.len() >= INLINE_ARGUMENTS {
                    return Err(Error::ForbiddenAllocation(Some(
                        "Attempted to call a function with too many arguments to fit inline when allocations are not allowed",
                    )));
                }
                let mut evaluated = Arguments::new();
                for (index, argument) in arguments.iter().enumerate() {
                    evaluated.push(self.evaluate_ast(argument, env).with_context(|| {
                        format!(
                            "Evaluating argument {} of call `{}`",
                            index + 1,
                            diagnostic_expression(callee)
                        )
                    })?);
                }
                let arguments = evaluated;

                // Postfix member calls distinguish stored function values from registered
                // methods. Only the latter receive the object as their leading argument.
                if let Expr::Get(object, member) = callee.as_ref() {
                    let object = self
                        .evaluate_ast(object, env)
                        .with_context(|| {
                            format!(
                                "Resolving the receiver of `{}`",
                                diagnostic_expression(callee)
                            )
                        })?;
                    let idx = match member {
                        Index::Int(i) => EvalValue::Int(*i),
                        Index::String(s) => EvalValue::String(s.clone()),
                    };
                    return self.call_member(
                        object,
                        idx,
                        &arguments,
                        env,
                    )
                    .with_context(|| format!("Call `{}`", diagnostic_expression(callee)));
                }
                if let Expr::Index(object, member) = callee.as_ref() {
                    let object = self
                        .evaluate_ast(object, env)
                        .with_context(|| {
                            format!(
                                "Resolving the receiver of `{}`",
                                diagnostic_expression(callee)
                            )
                        })?;
                    let member = self
                        .evaluate_ast(member, env)
                        .with_context(|| {
                            format!(
                                "Resolving the member of `{}`",
                                diagnostic_expression(callee)
                            )
                        })?;
                    return self
                        .call_member(object, member, &arguments, env)
                        .with_context(|| format!("Call `{}`", diagnostic_expression(callee)));
                }

                self.evaluate_ast(callee, env)
                    .with_context(|| {
                        format!(
                            "Resolving function `{}`",
                            diagnostic_expression(callee)
                        )
                    })?
                    .call(&arguments, self, env)
                    .with_context(|| format!("Call `{}`", diagnostic_expression(callee)))
            }
            Expr::Get(object, property) => {
                let resolved_object = self.evaluate_ast(object, env)?;
                let idx = match property {
                    Index::Int(i) => EvalValue::Int(*i),
                    Index::String(s) => EvalValue::String(s.clone()),
                };
                resolved_object
                    .get_member(&idx)
                    .with_context(|| {
                        format!(
                            "Accessing property `{property}` of {}",
                            resolved_object.diagnostic()
                        )
                    })
            }
            Expr::Index(object, index) => {
                let resolved_object = self.evaluate_ast(object, env)?;
                let resolved_index = self.evaluate_ast(index, env)?;
                resolved_object
                    .get_member(&resolved_index)
                    .with_context(|| {
                        format!(
                            "Indexing {} with {}",
                            resolved_object.diagnostic(),
                            resolved_index.diagnostic()
                        )
                    })
            }
            Expr::Slice { object, start, end, step } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to slice when allocations are not allowed")));
                }
                let object = self.evaluate_ast(object, env)?;
                let mut bound = |expr: &Option<Arc<Expr>>| -> Result<Option<i64>> {
                    match expr {
                        None => Ok(None),
                        Some(expr) => match self.evaluate_ast(expr, env)? {
                            EvalValue::Null => Ok(None),
                            EvalValue::Int(value) => Ok(Some(value)),
                            other => bail!(Type, "A slice bound or step must be an integer or null, got {}", other.diagnostic()),
                        },
                    }
                };
                let start = bound(start)?;
                let end = bound(end)?;
                let step = bound(step)?.unwrap_or(1);
                slice_value(&object, start, end, step)
            }
            Expr::Joker => Err(Error::InvalidJoker)
        }
    }

    /// Evaluates an expression in the given environment, using the engine's globals as the parent environment.
    pub fn evalexpr(&mut self, expression: &Expr, env: &Env) -> Result<EvalValue> {
        let globals = self.globals.clone();
        self.scoped(|engine| engine.evaluate_ast(expression, &env.clone().with_parent(&globals)))
    }
    /// Evaluates an expression in the given environment without allowing any allocations.
    pub fn evalexpr_noalloc(&mut self, expression: &Expr, env: &Env) -> Result<EvalValue> {
        let old = self.allow_alloc;
        self.allow_alloc = false;
        let result = self.evalexpr(expression, env);
        self.allow_alloc = old;
        result
    }

    /// Calls a stored member or registered method with the correct receiver semantics.
    fn call_member(
        &mut self,
        object: EvalValue,
        member: EvalValue,
        arguments: &[EvalValue],
        env: &Env,
    ) -> Result<EvalValue> {
        if let Some(function) = object.direct_member(&member)? {
            return function.call(arguments, self, env);
        }

        let function = object.get_member(&member)?;
        if !self.allow_alloc && arguments.len() + 1 > INLINE_ARGUMENTS {
            return Err(Error::ForbiddenAllocation(Some(
                "Attempted to call a method with too many arguments to fit inline when allocations are not allowed",
            )));
        }
        let mut method_arguments = Arguments::new();
        method_arguments.push(object);
        method_arguments.extend(arguments.iter().cloned());
        function.call(&method_arguments, self, env)
    }
    
    /// Evaluates one user-defined function in its captured lexical environment.
    ///
    /// Parameters and `args` have highest priority, followed by captured lexical values,
    /// engine globals, and unresolved caller bindings. The caller in [`EvalValue::call`]
    /// enforces the shared function-call depth limit.
    fn call_user_function(
        &mut self,
        closure: &FormulaClosure,
        arguments: &[EvalValue],
        env: &Env,
        name: &CallName,
    ) -> Result<EvalValue> {
        let function = &closure.definition;
        let parameters = function.parameters.as_deref().unwrap_or(&[]);
        if function.parameters.is_some() && arguments.len() < parameters.len() {
            return Err(Error::Arity {
                function: if self.allow_alloc { name.to_string() } else { String::new() },
                expected: ArgumentCount::AtLeast(parameters.len()),
                actual: arguments.len(),
            });
        }

        // The captures were validated when the closure was created.
        let captured_env = Env::from_arc_unchecked(closure.captures.clone());
        // Globals are placed before the remaining caller environment. A local value that
        // shadowed one of them at closure creation was captured and therefore still wins.
        let globals = self.globals.clone();
        let mut local_env = Env::new()
            .with_parent(&captured_env)
            .with_parent(&globals)
            .with_parent(env);
        if function.uses_args {
            if !self.allow_alloc {
                return Err(Error::ForbiddenAllocation(Some(
                    "Attempted to call a function that reads `args` when allocations are not allowed",
                )));
            }
            // can discard the result as we know "args" is a valid identifier.
            let _ = local_env.insert("args", EvalValue::Array(arguments.to_vec().into()));
        }
        // Each parameter binds in a frame of its own on top of `local_env`, so that calling a
        // function does not allocate.
        self.bind_parameters(parameters, arguments, &local_env, name, &mut |engine, env| {
            engine.evaluate_ast(&function.body, env).with_context(|| {
                format!(
                    "In {name}, body `{}`",
                    diagnostic_expression(&function.body)
                )
            })
        })
    }

    /// Binds `patterns` to the leading `values`, one stack frame per name, then runs `body`
    /// in the resulting environment.
    fn bind_parameters(
        &mut self,
        patterns: &[BindingPattern],
        values: &[EvalValue],
        env: &Env,
        name: &CallName,
        body: &mut dyn FnMut(&mut Self, &Env) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        let Some((pattern, rest)) = patterns.split_first() else {
            return body(self, env);
        };
        let mut in_body = false;
        let result = self.bind_then(pattern, values[0].clone(), env, &mut |engine, env| {
            in_body = true;
            engine.bind_parameters(rest, &values[1..], env, name, body)
        });
        if in_body {
            result
        } else {
            result.with_context(|| format!("Parameter {pattern} of {name}"))
        }
    }

    /// Evaluates `let bindings for body`. Each name binds in a frame of its own, held on the
    /// Rust stack, so that `let` does not allocate.
    fn eval_let(&mut self, bindings: &[(BindingPattern, Expr)], body: &Expr, env: &Env) -> Result<EvalValue> {
        let Some(((pattern, value), rest)) = bindings.split_first() else {
            return self.evaluate_ast(body, env).context("Evaluating the let body");
        };
        let value = self
            .evaluate_ast(value, env)
            .with_context(|| format!("Evaluating binding `let {pattern}`"))?;
        let mut in_body = false;
        let result = self.bind_then(pattern, value, env, &mut |engine, env| {
            in_body = true;
            engine.eval_let(rest, body, env)
        });
        if in_body {
            result
        } else {
            result.with_context(|| format!("Destructuring `let {pattern}`"))
        }
    }

    /// Binds `value` to `pattern` on top of `env`, then runs `then` in the extended
    /// environment. Names bind in stack frames ([`Env::frame`]): only a `*rest` capture, which
    /// builds a new list, allocates.
    ///
    /// Same rules and errors as [`BindingPattern::bind`].
    fn bind_then(
        &mut self,
        pattern: &BindingPattern,
        value: EvalValue,
        env: &Env,
        then: &mut dyn FnMut(&mut Self, &Env) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        match pattern {
            BindingPattern::Name(name) if name != "_" => {
                let frame = Env::frame(env, name, value);
                then(self, &frame)
            }
            BindingPattern::Joker | BindingPattern::Name(_) => then(self, env),
            BindingPattern::List(patterns) => {
                let extra = pattern.list_extra(patterns, &value)?;
                let EvalValue::Array(values) = &value else {
                    unreachable!("list_extra accepts only lists")
                };
                self.bind_list_then(patterns, values, extra, env, then)
            }
            BindingPattern::Rest { .. } => {
                bail!(InvalidArgument, "A rest capture must belong to a list pattern");
            }
            BindingPattern::RestJoker => {
                bail!(InvalidArgument, "A rest joker must belong to a list pattern");
            }
        }
    }

    /// Binds the elements of a list to `patterns`, where a rest capture takes `extra`
    /// elements, then runs `then`.
    fn bind_list_then(
        &mut self,
        patterns: &[BindingPattern],
        values: &[EvalValue],
        extra: usize,
        env: &Env,
        then: &mut dyn FnMut(&mut Self, &Env) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        let Some((pattern, rest)) = patterns.split_first() else {
            return then(self, env);
        };
        match pattern {
            BindingPattern::RestJoker => self.bind_list_then(rest, &values[extra..], extra, env, then),
            BindingPattern::Rest { rest: name } if name == "_" => {
                self.bind_list_then(rest, &values[extra..], extra, env, then)
            }
            BindingPattern::Rest { rest: name } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some(
                        "Attempted to capture `*rest` when allocations are not allowed",
                    )));
                }
                let frame = Env::frame(env, name, EvalValue::Array(values[..extra].into()));
                self.bind_list_then(rest, &values[extra..], extra, &frame, then)
            }
            _ => self.bind_then(pattern, values[0].clone(), env, &mut |engine, env| {
                engine.bind_list_then(rest, &values[1..], extra, env, then)
            }),
        }
    }

    /// Charges the result of `+` and `*` on strings, lists and dictionaries before it is built.
    fn charge_binary(&mut self, operator: &BinaryOperator, left: &EvalValue, right: &EvalValue) -> Result<()> {
        match (operator, left, right) {
            (BinaryOperator::Add, EvalValue::String(a), EvalValue::String(b)) => {
                self.charge_alloc(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Add, EvalValue::Array(a), EvalValue::Array(b)) => {
                self.charge_items::<EvalValue>(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Add, EvalValue::Object(a), EvalValue::Object(b)) => {
                self.charge_items::<(EvalKey, EvalValue, u64)>(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Multiply, EvalValue::String(text), EvalValue::Int(count))
            | (BinaryOperator::Multiply, EvalValue::Int(count), EvalValue::String(text)) if *count > 1 => {
                let count = usize::try_from(*count).unwrap_or(usize::MAX);
                self.charge_alloc(text.len().saturating_mul(count))
            },
            (BinaryOperator::Multiply, EvalValue::Array(a), EvalValue::Int(count))
            | (BinaryOperator::Multiply, EvalValue::Int(count), EvalValue::Array(a)) if *count > 1 => {
                let count = usize::try_from(*count).unwrap_or(usize::MAX);
                self.charge_items::<EvalValue>(a.len().saturating_mul(count))
            },
            _ => Ok(()),
        }
    }

    /// Expands one comprehension source into local environments with bound loop variables.
    fn comprehension_bindings<'a>(
        &mut self,
        comprehension: &Comprehension,
        env: &Env<'a>,
    ) -> Result<Vec<Env<'a>>> {
        let iterable = self.evaluate_ast(&comprehension.iterable, env)?;
        let rows = comprehension_rows(iterable, comprehension.targets.len())?;
        let pattern = if comprehension.targets.len() == 1 {
            comprehension.targets[0].clone()
        } else {
            BindingPattern::List(comprehension.targets.to_vec())
        };
        rows.into_iter()
            .map(|row| {
                let mut local_env = env.clone();
                let value = if comprehension.targets.len() == 1 {
                    row[0].clone()
                } else {
                    EvalValue::Array(row.clone())
                };
                pattern.bind(value, &mut local_env)
                    .with_context(|| format!("Destructuring comprehension with {pattern}"))?;
                Ok(local_env)
            })
            .collect()
    }

    /// Finds a builtin function by name in the global environment.
    /// Returns an error if the builtin is missing or not defined.
    fn find_builtin(&self, name: &str) -> Result<Arc<dyn Fn(&[EvalValue], &mut FormulaEngine, &Env) -> Result<EvalValue>>> {
        for (_, builtin) in self.globals.iter() {
            match builtin {
                EvalValue::Func(f) => {
                    match f.as_ref() {
                        Function::Builtin(builtin_name, code) if builtin_name.as_ref() == name => {
                            return Ok(code.clone());
                        },
                        Function::Deferred(builtin_name) if builtin_name.as_ref() == name => {
                            return Err(Error::MissingBuiltin { name: name.to_string(), message: "The builtin exists but is not defined".into() });
                        },
                        _ => {},
                    }
                },
                _ => {},
            }
        }
        Err(Error::MissingBuiltin { name: name.to_string(), message: "The builtin does not exist".into() })
    }
}

/// Checks if the given string is a valid identifier, consisting only of word characters (not starting with a digit) and is non-empty.
pub fn is_identifier(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if s.chars().next().map_or(false, |c| c.is_ascii_digit()) {
        return false;
    }
    for c in s.chars() {
        if !is_word(c) {
            return false;
        }
    }
    if is_reserved_binding(s) {
        return false;
    }
    true
}

/// Estimates the length of `value`'s text form (`Display`, `repr` or `display`),
/// returning `limit` as soon as the estimate reaches it.
///
/// Lists and dictionaries share their contents, so the text of a small value can be far
/// larger than its memory. Walking with an explicit stack and an early exit keeps this
/// check bounded by `limit` and safe for deeply nested values.
fn text_size_bound(value: &EvalValue, limit: usize) -> usize {
    // A stack of iterators keeps the walk's own memory proportional to nesting depth.
    let mut total = 0_usize;
    let mut stack: Vec<Box<dyn Iterator<Item = &EvalValue> + '_>> =
        vec![Box::new(std::iter::once(value))];
    while let Some(items) = stack.last_mut() {
        let Some(value) = items.next() else {
            stack.pop();
            continue;
        };
        let own = match value {
            EvalValue::String(text) => text.len().saturating_add(2),
            EvalValue::Array(values) => {
                stack.push(Box::new(values.iter()));
                values.len().saturating_mul(2).saturating_add(2)
            }
            EvalValue::Object(entries) => {
                stack.push(Box::new(entries.iter().flat_map(|(key, value)| [&key.0, value])));
                entries.len().saturating_mul(4).saturating_add(2)
            }
            EvalValue::Func(_) | EvalValue::Type(_) => 64,
            _ => 24,
        };
        total = total.saturating_add(own);
        if total >= limit {
            return limit;
        }
    }
    total
}

/// Attempts to convert an i64 to f64, ensuring no precision loss.
fn try_i64_to_f64(value: i64) -> Result<f64> {
    // Max integer f64 can represent precisely is 2^53 - 1
    const MAX_SAFE_INT: i64 = (1 << 53) - 1;
    const MIN_SAFE_INT: i64 = -MAX_SAFE_INT;

    if value >= MIN_SAFE_INT && value <= MAX_SAFE_INT {
        Ok(value as f64)
    } else {
        Err(Error::Overflow("int unrepresentable as a float".into()))
    }
}

/// Validates the number of arguments supplied to a formula function or method.
/// A function name for an error, or an empty name when allocations are forbidden.
fn owned_name(name: &str) -> String {
    if crate::err::alloc_forbidden() {
        String::new()
    } else {
        name.to_owned()
    }
}

fn expect_arity(name: &str, arguments: &[EvalValue], expected: usize) -> Result<()> {
    if arguments.len() != expected {
        return Err(Error::Arity {
            function: owned_name(name), expected: ArgumentCount::Exactly(expected),
            actual: arguments.len(),
        });
    }
    Ok(())
}

/// Checks that a call to `name` received between `min` and `max` arguments, inclusive.
///
/// # Errors
///
/// [`Error::Arity`] with the accepted range when `actual` is outside it.
fn expect_arity_between(name: &str, actual: usize, min: usize, max: usize) -> Result<()> {
    if !(min..=max).contains(&actual) {
        return Err(Error::Arity {
            function: owned_name(name), expected: ArgumentCount::Between { min, max }, actual,
        });
    }
    Ok(())
}

/// Computes `base ** exponent % modulo` by square-and-multiply, in `O(log exponent)` steps
/// and without building the full power. Backs the three-argument form of `pow`.
///
/// # Errors
///
/// [`Error::NumericDomain`] when `modulo` is zero or negative, or `exponent` is negative.
fn pow_mod(base: i64, exponent: i64, modulo: i64) -> Result<i64> {
    if modulo == 0 {
        return Err(Error::NumericDomain("modulo by zero".into()));
    }
    if modulo < 0 {
        return Err(Error::NumericDomain("modulo must be positive".into()));
    }
    if exponent < 0 {
        return Err(Error::NumericDomain("exponent must be nonnegative".into()));
    }
    if modulo == 1 {
        return Ok(0);
    }
    let mut result = 1_i128;
    let mut base: i128 = base.rem_euclid(modulo) as i128;
    let modulo: i128 = modulo as i128;
    let mut exponent = exponent;
    while exponent > 0 {
        if exponent % 2 == 1 {
            result = (result * base) % modulo;
        }
        exponent /= 2;
        base = (base * base) % modulo;
    }
    Ok(result as i64)
}

/// Raises one numeric value to another numeric power.
fn power_values(base: &EvalValue, exponent: &EvalValue, modulo: Option<&EvalValue>) -> Result<EvalValue> {
    let modulo = modulo.map(|m| match m {
        EvalValue::Int(value) => Ok(*value),
        _ => bail!(Type, "modulo must be an integer"),
    }).transpose()?;
    if let (EvalValue::Int(base), EvalValue::Int(exponent)) = (base, exponent) {
        if *exponent >= 0 {
            if let Some(modulo) = modulo {
                return pow_mod(*base, *exponent, modulo).map(EvalValue::Int);
            }
            let exponent = u32::try_from(*exponent)
                .map_err(|_| error!(Overflow, "The exponent for pow is too large"))?;
            return base
                .checked_pow(exponent)
                .map(EvalValue::Int)
                .ok_or_else(|| error!(Overflow, "Numeric overflow in pow"));
        }
        if modulo.is_some() {
            return Err(Error::InvalidArgument("pow's modulo must be > 0".into()))
        }
    }
    if modulo.is_some() {
        return Err(Error::InvalidArgument("pow mod is not supported for float operands".into()))
    }

    let base = match base {
        EvalValue::Int(value) => try_i64_to_f64(*value)?,
        EvalValue::Float(value) => *value,
        _ => bail!(Type, "pow base must be numeric"),
    };
    let exponent = match exponent {
        EvalValue::Int(value) => try_i64_to_f64(*value)?,
        EvalValue::Float(value) => *value,
        _ => bail!(Type, "pow exponent must be numeric"),
    };
    if base == 0.0 && exponent < 0.0 {
        bail!(NumericDomain, "pow cannot raise zero to a negative power")
    }
    if base < 0.0 && exponent.fract() != 0.0 {
        bail!(NumericDomain, "pow does not support complex results")
    }
    let result = base.powf(exponent);
    Ok(EvalValue::Float(result))
}

/// Sums numeric list values while preserving an integral result when possible.
fn sum_values(values: &[EvalValue]) -> Result<EvalValue> {
    let mut integer_total = 0_i64;
    let mut float_total = 0.0_f64;
    let mut has_float = false;
    for value in values {
        match value {
            EvalValue::Int(value) => {
                if has_float {
                    float_total += *value as f64;
                } else {
                    integer_total = integer_total
                        .checked_add(*value)
                        .ok_or_else(|| error!(Overflow, "Numeric overflow in sum"))?;
                }
            }
            EvalValue::Bool(value) => {
                let value = if *value { 1_i64 } else { 0_i64 };
                if has_float {
                    float_total += value as f64;
                } else {
                    integer_total = integer_total
                        .checked_add(value)
                        .ok_or_else(|| error!(Overflow, "Numeric overflow in sum"))?;
                }
            }
            EvalValue::Float(value) => {
                if !has_float {
                    float_total = integer_total as f64;
                    has_float = true;
                }
                float_total += value;
            }
            value => bail!(Type,
                "sum cannot add {}: every list element must be numeric",
                value.diagnostic()
            ),
        }
    }
    if has_float {
        Ok(EvalValue::Float(float_total))
    } else {
        Ok(EvalValue::Int(integer_total))
    }
}

/// Multiplies numeric list values while preserving an integral result when possible.
fn mul_values(values: &[EvalValue]) -> Result<EvalValue> {
    let mut integer_total = 1_i64;
    let mut float_total = 1.0_f64;
    let mut has_float = false;
    for value in values {
        match value {
            EvalValue::Int(value) => {
                if has_float {
                    float_total *= *value as f64;
                } else {
                    integer_total = integer_total
                        .checked_mul(*value)
                        .ok_or_else(|| error!(Overflow, "Numeric overflow in mul"))?;
                }
            }
            EvalValue::Bool(value) => {
                let value = if *value { 1_i64 } else { 0_i64 };
                if has_float {
                    float_total *= value as f64;
                } else {
                    integer_total = integer_total
                        .checked_mul(value)
                        .ok_or_else(|| error!(Overflow, "Numeric overflow in mul"))?;
                }
            }
            EvalValue::Float(value) => {
                if !has_float {
                    float_total = integer_total as f64;
                    has_float = true;
                }
                float_total *= value;
            }
            value => bail!(Type,
                "mul cannot multiply {}: every list element must be numeric",
                value.diagnostic()
            ),
        }
    }
    if has_float {
        Ok(EvalValue::Float(float_total))
    } else {
        Ok(EvalValue::Int(integer_total))
    }
}

/// Returns the position of the first occurrence of `needle` in `haystack`, counted in
/// characters (not bytes), or `null` when it does not occur.
fn indexof_str(haystack: &str, needle: &str) -> EvalValue {
    if let Some(index) = haystack.find(needle) {
        let scalar_index = haystack[..index].chars().count();
        EvalValue::Int(scalar_index as i64)
    } else {
        EvalValue::Null
    }
}
/// Returns the key of the first entry (in insertion order) whose value equals `needle` with
/// formula `==`, or `null` when there is none.
fn indexof_object(haystack: &IndexMap<EvalKey, EvalValue>, needle: &EvalValue) -> EvalValue {
    for (key, value) in haystack.iter() {
        if value == needle {
            return key.0.clone();
        }
    }
    EvalValue::Null
}
/// Pairs up the lists element by element: the result's `i`-th row is a list of the `i`-th
/// element of every input. It stops at the shortest input, and an empty input list of lists
/// gives an empty result.
fn zip_arrays(arrays: &[Arc<[EvalValue]>]) -> EvalValue {
    let mut res = Vec::new();
    let mut its = arrays.iter().map(|array| array.iter()).collect::<Vec<_>>();
    loop {
        let mut row = Vec::new();
        for it in &mut its {
            if let Some(value) = it.next() {
                row.push(value.clone());
            } else {
                return EvalValue::Array(res.into());
            }
        }
        res.push(EvalValue::Array(row.into()));
    }
}

/// Follows `path` into nested lists and dictionaries: a segment that parses as a
/// non-negative integer indexes a list, any other segment is a dictionary key.
///
/// # Errors
///
/// When a segment is missing, returns `default` if one was given, and otherwise
/// [`Error::IndexOutOfBounds`] or [`Error::UnknownKey`]. A type error when a segment meets a
/// value it cannot index (including a numeric segment on a dictionary).
fn get_path(obj: &EvalValue, path: &[&str], default: Option<EvalValue>) -> Result<EvalValue> {
    if path.is_empty() {
        return Ok(obj.clone());
    }
    match (obj, path[0].parse::<usize>()) {
        (EvalValue::Array(values), Ok(index)) => {
            if let Some(value) = values.get(index) {
                get_path(value, &path[1..], default)
            } else {
                default.ok_or_else(|| Error::IndexOutOfBounds { index: index as i128, length: values.len() })
            }
        }
        (EvalValue::Object(values), Err(_)) => {
            let key = EvalKey(EvalValue::String(path[0].into())); 
            if let Some(value) = values.get(&key) {
                get_path(value, &path[1..], default)
            } else {
                default.ok_or_else(|| Error::UnknownKey { key: path[0].to_owned() })
            }
        }
        _ => bail!(Type,
            "Cannot access segment `{}` in {}: traversal requires a list indexed by an integer or a dictionary indexed by a string",
            path[0],
            obj.diagnostic()
        ),
    }
}
/// Returns whether [`get_path`] would find a value at `path`. Never fails.
fn has_path(obj: &EvalValue, path: &[&str]) -> bool {
    if path.is_empty() {
        return true;
    }
    match (obj, path[0].parse::<usize>()) {
        (EvalValue::Array(values), Ok(index)) => values
            .get(index)
            .map_or(false, |value| has_path(value, &path[1..])),
        (EvalValue::Object(values), Err(_)) => values
            .get(&EvalKey(EvalValue::String(path[0].into())))
            .map_or(false, |value| has_path(value, &path[1..])),
        _ => false,
    }
}
/// Shuffles `values` in place with the Fisher-Yates algorithm, so every order is equally
/// likely and the result depends only on the engine's RNG state.
fn shuffle(values: &mut [EvalValue], rng: &mut impl Rng) {
    for i in (1..values.len()).rev() {
        let j = rng.random_range(0..=i);
        values.swap(i, j);
    }
}
/// Returns the smallest (`ord == Less`) or largest (`ord == Greater`) of `values` by formula
/// ordering. On ties the first one wins. A value that cannot be compared with the current
/// best (NaN, or a value of another type) is skipped rather than reported.
///
/// # Errors
///
/// Fails when `values` is empty.
fn minmax(values: &[EvalValue], ord: Ordering) -> Result<EvalValue> {
    let mut iter = values.iter();
    let first = iter
        .next()
        .ok_or_else(|| error!(InvalidArgument, "min/max requires at least one argument"))?;
    let mut best = first.clone();
    for value in iter {
        if value.partial_cmp(&best) == Some(ord) {
            best = value.clone();
        }
    }
    Ok(best)
}

/// Parses a formula expression without evaluating it.
///
/// An optional outer `${...}` wrapper is accepted. This is used while loading declared
/// functions and by authoring tools that need syntax validation without a runtime environment.
///
/// # Errors
///
/// Returns tokenizer or parser errors for malformed input.
pub fn validate_formula_syntax(expression: &str) -> Result<()> {
    let expression = full_formula(expression).unwrap_or(expression);
    let expression = strip_formula_dollars(expression);
    let tokens = Tokenizer::new(&expression)
        .tokenize()
        .with_context(|| format!("Lexical error in formula '{expression}'"))?;
    Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expression}'"))?;
    Ok(())
}

/// Parses the next expression, stopping when the grammar cannot extend it.
///
/// Returns the expression and the zero-based byte offset immediately after
/// its last token. 
/// The offset counts UTF-8 bytes, not Unicode scalar values.
/// Text following the expression does not need to be valid formula syntax.
///
/// # Errors
///
/// Returns an error for an empty or invalid expression, including an incomplete
/// continuation such as `a +` or `a(`.
///
/// # Examples
///
/// ```
/// let (_, end) = formulas::parse_next("a*a+3, b+5")?;
/// assert_eq!(end, 5);
/// # Ok::<(), formulas::Error>(())
/// ```
pub fn parse_next(source: &str) -> Result<(Expr, usize)> {
    let mut parser = Parser::new(Vec::new());
    parser.tokenizer = Some(Tokenizer::new(source));
    let expression = parser
        .parse_expression()
        .map_err(|error| parser.lexical_error.take().unwrap_or(error))?;
    let char_end = parser.token_ends[parser.position - 1];
    let byte_end = source.char_indices().nth(char_end).map(|(i, _)| i).unwrap_or(source.len());
    Ok((expression, byte_end))
}

/// Returns whether a text contains at least one unescaped formula substitution.
pub fn has_formula_substitution(text: &str) -> bool {
    let chars = text.chars().collect::<Vec<_>>();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] != '$' {
            index += 1;
            continue;
        }
        if chars.get(index + 1) == Some(&'$') {
            index += 2;
            continue;
        }
        if chars.get(index + 1) == Some(&'{') {
            return true;
        }
        if chars.get(index + 1).copied().map(is_word).unwrap_or(false) {
            return true;
        }
        index += 1;
    }
    false
}

/// Extracts the expression from a string that consists entirely of one formula.
/// 
/// Leading and trailing whitespace is allowed outside the formula, but only if it is not wrapped in `${...}`, in which case the delimiters must be at the very start and end of the string.
///
pub fn full_formula(text: &str) -> Option<&str> {
    if !text.starts_with("${") {
        let text = text.trim();
        let (_next_expr, end) = parse_next(text).ok()?;
        if end != text.len() {
            return None;
        }
        return Some(&text[..end]);
    }
    let chars = text.chars().collect::<Vec<_>>();
    let end = find_formula_end(&chars, 2)?;
    if end + 1 != chars.len() || end == 2 {
        return None;
    }
    Some(&text[2..text.len() - 1])
}
/// Extracts the expression from a string that consists entirely of one formula.
/// 
/// Only considers formulas that are fully wrapped in `${...}`.
///
pub fn fully_wrapped_formula(text: &str) -> Option<&str> {
    if !text.starts_with("${") {
        return None;
    }
    let chars = text.chars().collect::<Vec<_>>();
    let end = find_formula_end(&chars, 2)?;
    if end + 1 != chars.len() || end == 2 {
        return None;
    }
    Some(&text[2..text.len() - 1])
}

/// Finds the closing quote of a string whose entire contents are one `${...}` formula.
///
/// Embedded formulas can use the same quote character for the outer
/// formula-language string and for literals inside the embedded formula, such
/// as `'${status == 'ready'}'`. The `${...}` delimiters make the intended outer
/// boundary unambiguous, so the tokenizer can preserve the complete formula
/// string instead of stopping at its first inner quote.
fn quoted_formula_literal_end(chars: &[char], quote_start: usize) -> Option<usize> {
    let quote = *chars.get(quote_start)?;
    if !matches!(quote, '\'' | '"')
        || chars.get(quote_start + 1) != Some(&'$')
        || chars.get(quote_start + 2) != Some(&'{')
    {
        return None;
    }

    let formula_end = find_formula_end(chars, quote_start + 3)?;
    (chars.get(formula_end + 1) == Some(&quote)).then_some(formula_end + 1)
}

/// Finds the closing delimiter of an inline formula while ignoring dictionary braces and strings.
fn find_formula_end(chars: &[char], start: usize) -> Option<usize> {
    let mut brace_depth = 0_usize;
    let mut quote = None;
    let mut escaped = false;
    for (index, character) in chars.iter().copied().enumerate().skip(start) {
        if let Some(active_quote) = quote {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == active_quote {
                quote = None;
            }
            continue;
        }
        match character {
            '\'' | '"' => quote = Some(character),
            '{' => brace_depth += 1,
            '}' if brace_depth == 0 => return Some(index),
            '}' => brace_depth -= 1,
            _ => {}
        }
    }
    None
}

/// Converts an iterable value into rows suitable for comprehension variable binding.
fn comprehension_rows(iterable: EvalValue, target_count: usize) -> Result<Arc<[Arc<[EvalValue]>]>> {
    match (iterable, target_count) {
        (EvalValue::Array(values), 1) => Ok(values.into_iter().map(|value| vec![value.clone()].into()).collect::<Arc<[Arc<[EvalValue]>]>>()),
        (EvalValue::Array(values), _) => values
            .iter()
            .map(|value| match value {
                EvalValue::Array(row) => Ok(row.clone()),
                _ => bail!(Type, "List unpacking requires nested lists"),
            })
            .collect(),
        (EvalValue::Object(values), 1) => Ok(values
            .keys()
            .map(|key| vec![key.0.clone()].into())
            .collect::<Arc<[Arc<[EvalValue]>]>>()),
        (EvalValue::Object(values), 2) => Ok(values
            .iter()
            .map(|(key, value)| vec![key.0.clone(), value.clone()].into())
            .collect::<Arc<[Arc<[EvalValue]>]>>()),
        (EvalValue::Object(_), expected) => bail!(InvalidArgument,
            "A dictionary can be iterated with one variable (key) or two variables (key, value), not {expected}"
        ),
        (EvalValue::String(value), 1) => Ok(value
            .chars()
            .map(|character| vec![EvalValue::String(Arc::from(character.to_string()))].into())
            .collect::<Arc<[Arc<[EvalValue]>]>>()),
        (EvalValue::String(_), _) => {
            bail!(InvalidArgument, "A string can only be iterated with one variable")
        }
        (value, _) => bail!(Type,
            "A comprehension cannot iterate over {}: a list, dictionary, or string is required",
            value.diagnostic()
        ),
    }
}

/// Rounds a number using Python-compatible halfway-to-even semantics.
fn python_round(value: f64, digits: i64) -> Result<f64> {
    let digits = i32::try_from(digits).map_err(|_| error!(InvalidArgument, "Number of decimal places out of range"))?;
    let factor = 10_f64.powi(digits);
    
    if !factor.is_finite() || factor == 0.0 {
        bail!(InvalidArgument, "Number of decimal places out of range")
    }
    let scaled = value * factor;
    if !scaled.is_finite() {
        bail!(NumericDomain, "Cannot round this value")
    }
    // let floor = scaled.floor();
    // let fraction = scaled - floor;
    // let tolerance = f64::EPSILON * scaled.abs().max(1.0) * 4.0;
    let rounded = scaled.round_ties_even();
    Ok(rounded / factor)
}

/// Removes optional formula sigils from a variable reference.
fn strip_formula_dollars(expression: &str) -> String {
    let chars: Vec<char> = expression.chars().collect();
    let mut output = String::new();
    let mut index = 0;
    let mut quote = None;
    let mut escaped = false;
    while index < chars.len() {
        let character = chars[index];
        if let Some(active_quote) = quote {
            output.push(character);
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == active_quote {
                quote = None;
            }
            index += 1;
            continue;
        }
        if matches!(character, '\'' | '"') {
            if let Some(quote_end) = quoted_formula_literal_end(&chars, index) {
                output.extend(chars[index..=quote_end].iter());
                index = quote_end + 1;
                continue;
            }
            quote = Some(character);
            output.push(character);
            index += 1;
            continue;
        }
        if character == '$'
            && chars
                .get(index + 1)
                .is_some_and(|character| is_word(*character))
        {
            index += 1;
            continue;
        }
        output.push(character);
        index += 1;
    }
    output
}

/// Returns whether a character may participate in an identifier.
fn is_word(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

/// Extracts a list or Unicode-character string slice with clamped, exclusive bounds.
fn slice_value(
    value: &EvalValue,
    start: Option<i64>,
    end: Option<i64>,
    step: i64,
) -> Result<EvalValue> {
    if step == 0 {
        bail!(InvalidArgument, "A slice step cannot be zero");
    }
    let characters;
    let length = match value {
        EvalValue::Array(values) => {
            characters = Vec::new();
            values.len()
        }
        EvalValue::String(text) => {
            characters = text.chars().collect::<Vec<_>>();
            characters.len()
        }
        other => bail!(Type,
            "A slice requires a list or string, got {}",
            other.diagnostic()
        ),
    } as i128;
    let reverse = step < 0;
    // i128 avoids overflow for extreme i64 bounds and steps, including i64::MIN.
    let normalize = |bound: i64| {
        let bound = bound as i128;
        let bound = if bound < 0 { length + bound } else { bound };
        if reverse {
            bound.clamp(-1, length - 1)
        } else {
            bound.clamp(0, length)
        }
    };
    let mut index = start
        .map(normalize)
        .unwrap_or(if reverse { length - 1 } else { 0 });
    let stop = end
        .map(normalize)
        .unwrap_or(if reverse { -1 } else { length });
    let mut values = Vec::new();
    let mut text = String::new();
    while if reverse { index > stop } else { index < stop } {
        match value {
            EvalValue::Array(source) => values.push(source[index as usize].clone()),
            EvalValue::String(_) => text.push(characters[index as usize]),
            _ => unreachable!(),
        }
        index += step as i128;
    }
    Ok(match value {
        EvalValue::Array(_) => EvalValue::Array(values.into()),
        _ => EvalValue::String(text.into()),
    })
}

/// Normalizes a possibly negative index against a collection length.
fn normalize_index(index: i64, length: usize) -> Result<usize> {
    let requested = index;
    let length = length as i64;
    let index = if index < 0 { length + index } else { index };
    if index < 0 || index >= length {
        return Err(Error::IndexOutOfBounds { index: requested as i128, length: length as usize });
    }
    Ok(index as usize)
}

/// Applies one binary operator to two already evaluated operands.
///
/// # Errors
///
/// Returns an error for unsupported operand types, division by zero, invalid shifts, or other
/// operator-specific domain failures.
fn evaluate_binary(
    operator: &BinaryOperator,
    left: EvalValue,
    right: EvalValue,
    engine: &FormulaEngine,
) -> Result<EvalValue> {
    match operator {
        BinaryOperator::Add => left.checked_try_add(&right, engine),
        BinaryOperator::Subtract => {
            numeric_binary(left, right, |a, b| a - b, |a, b| a.checked_sub(b))
        }
        BinaryOperator::Multiply => left.checked_try_mul(&right, engine),
        BinaryOperator::Divide => {
            let divisor = right
                .to_f64()
                .with_context(|| format!("The divisor is {}", right.diagnostic()))?;
            if divisor == 0.0 {
                bail!(DivisionByZero,
                    "Cannot divide {} by {}: division by zero",
                    left.diagnostic(),
                    right.diagnostic()
                )
            }
            let dividend = left
                .to_f64()
                .with_context(|| format!("The dividend is {}", left.diagnostic()))?;
            Ok(EvalValue::Float(dividend / divisor))
        }
        BinaryOperator::FloorDivide => floor_divide(left, right),
        BinaryOperator::Modulo => modulo_values(left, right),
        BinaryOperator::Power => power_values(&left, &right, None),
        BinaryOperator::Equal => Ok(EvalValue::Bool(values_equal(&left, &right))),
        BinaryOperator::NotEqual => Ok(EvalValue::Bool(!values_equal(&left, &right))),
        BinaryOperator::StrictEqual => Ok(EvalValue::Bool(left.strict_eq(&right))),
        BinaryOperator::StrictNotEqual => Ok(EvalValue::Bool(!left.strict_eq(&right))),
        BinaryOperator::Less => Ok(EvalValue::Bool(
            compare_values(&left, &right)? == Ordering::Less,
        )),
        BinaryOperator::LessEqual => Ok(EvalValue::Bool(matches!(
            compare_values(&left, &right)?,
            Ordering::Less | Ordering::Equal
        ))),
        BinaryOperator::Greater => Ok(EvalValue::Bool(
            compare_values(&left, &right)? == Ordering::Greater,
        )),
        BinaryOperator::GreaterEqual => Ok(EvalValue::Bool(matches!(
            compare_values(&left, &right)?,
            Ordering::Greater | Ordering::Equal
        ))),
        BinaryOperator::In => Ok(EvalValue::Bool(contains_value(&right, &left)?)),
        BinaryOperator::NotIn => Ok(EvalValue::Bool(!contains_value(&right, &left)?)),
        BinaryOperator::BitAnd => bitwise_binary(left, right, "&", |a, b| a & b, None),
        BinaryOperator::BitXor => bitwise_binary(left, right, "^", |a, b| a ^ b, None),
        BinaryOperator::BitOr => bitwise_binary(left, right, "|", |a, b| a | b, None),
        BinaryOperator::Xor => Ok(EvalValue::Bool(left.truthy() != right.truthy())),
        BinaryOperator::And | BinaryOperator::Or | BinaryOperator::Coalesce => unreachable!("handled by short-circuit evaluation"),
        BinaryOperator::LeftShift => bitwise_binary(
            left, 
            right, 
            "<<", 
            |a, b| if b > u32::MAX as i64 { 0 } else { a.unbounded_shl(b as u32) },
            Some(&|_, b| b >= 0),
        ),
        BinaryOperator::RightShift => bitwise_binary(
            left, 
            right, 
            ">>", 
            |a, b| if b > u32::MAX as i64 { if a >= 0 { 0 } else { -1 } } else { a.unbounded_shr(b as u32) },
            Some(&|_, b| b >= 0),
        ),
        BinaryOperator::LogicRightShift => bitwise_binary(
            left,
            right,
            ">>>",
            |a, b| if b > u32::MAX as i64 { 0 } else { (a as u64).unbounded_shr(b as u32) as i64 },
            Some(&|_, b| b >= 0),
        ),
    }
}

/// Implements `range(stop)`, `range(start, stop)` and `range(start, stop, step)`, with
/// Python's semantics: integers from `start` (default 0) up to but excluding `stop`, every
/// `step` (default 1, may be negative). An empty range is not an error.
///
/// The length is computed first, in 128-bit arithmetic so it cannot overflow, and checked
/// against the memory limit before anything is allocated.
///
/// # Errors
///
/// Fails for a zero step, a wrong number of arguments, non-integer arguments, or a range too
/// large for the memory limit.
fn range_values(args: &[&EvalValue], formula: &mut FormulaEngine) -> Result<EvalValue> {
    let (start, stop, step) = match args.len() {
        1 => (0_i64, args[0].to_i64()?, 1_i64),
        2 => (args[0].to_i64()?, args[1].to_i64()?, 1_i64),
        3 => (args[0].to_i64()?, args[1].to_i64()?, args[2].to_i64()?),
        _ => return Err(Error::Arity {
            function: "range".into(), expected: ArgumentCount::Between { min: 1, max: 3 }, actual: args.len(),
        }),
    };
    if step == 0 {
        bail!(InvalidArgument, "range cannot have a zero step")
    }
    // Size the whole list up front, so an oversized range fails before allocating.
    let (start_wide, stop_wide, step_wide) = (start as i128, stop as i128, step as i128);
    let count = if step > 0 && start < stop {
        (stop_wide - start_wide + step_wide - 1) / step_wide
    } else if step < 0 && start > stop {
        (start_wide - stop_wide - step_wide - 1) / -step_wide
    } else {
        0
    };
    let mut values = formula.try_vec(usize::try_from(count).unwrap_or(usize::MAX))?;
    let mut current = start;
    if step > 0 {
        while current < stop {
            values.push(EvalValue::Int(current));
            let check = current.checked_add(step);
            if let Some(next) = check {
                current = next;
            } else {
                break;
            }
        }
    } else {
        while current > stop {
            values.push(EvalValue::Int(current));
            let check = current.checked_add(step);
            if let Some(next) = check {
                current = next;
            } else {
                break;
            }
        }
    }
    Ok(EvalValue::Array(values.into()))
}
/// Implements `list.pop(index)`: returns `[rest, popped]`, where `popped` is the element at
/// `i` (the last one by default) and `rest` a new list without it. Lists are immutable, so
/// the original is unchanged.
///
/// # Errors
///
/// Fails on an empty list or an index past the end.
fn pop_values(array: &[&EvalValue], i: Option<usize>) -> Result<EvalValue> {
    if array.is_empty() {
        bail!(InvalidArgument, "pop cannot be called on an empty list")
    }
    let index = i.unwrap_or(array.len() - 1);
    if index >= array.len() {
        return Err(Error::IndexOutOfBounds { index: index as i128, length: array.len() });
    }
    let mut values = array.iter().map(|v| (*v).clone()).collect::<Vec<_>>();
    let popped = values.remove(index);
    Ok(EvalValue::Array(
        vec![EvalValue::Array(values.into()), popped].into(),
    ))
}

/// Applies a numeric binary operator after coercing compatible operands.
fn numeric_binary(
    left: EvalValue,
    right: EvalValue,
    float_operation: impl FnOnce(f64, f64) -> f64,
    int_operation: impl FnOnce(i64, i64) -> Option<i64>,
) -> Result<EvalValue> {
    match (&left, &right) {
        (EvalValue::Int(left), EvalValue::Int(right)) => int_operation(*left, *right)
            .map(EvalValue::Int)
            .ok_or_else(|| error!(Overflow, "Numeric overflow")),
        _ => Ok(EvalValue::Float(float_operation(
            left.to_f64()?,
            right.to_f64()?,
        ))),
    }
}

/// Performs Python-style floor division and reports division by zero.
fn floor_divide(left: EvalValue, right: EvalValue) -> Result<EvalValue> {
    left.try_floor_div(&right)
}

/// Computes the floor division and modulo of two integers, returning an error if division by zero or overflow occurs.
fn checked_floor_div_mod(lhs: i64, rhs: i64) -> Result<(i64, i64)> {
    if rhs == 0 {
        return Err(Error::DivisionByZero("Division by zero in floor divmod".into()));
    }
    let mut q = lhs.checked_div(rhs).ok_or_else(|| Error::Overflow("Overflow on floor divmod".into()))?;
    let mut r = lhs.wrapping_rem(rhs);
    if r != 0 && (r < 0) != (rhs < 0) {
        // errors should not occur here because we already checked for division by zero and used wrapping arithmetic.
        q = q.checked_sub(1).ok_or_else(|| Error::Overflow("Overflow on floor divmod".into()))?;
        r = r.checked_add(rhs).ok_or_else(|| Error::Overflow("Overflow on floor divmod".into()))?;
    }
    Ok((q, r))
}

/// Computes the floor division and modulo of two floating-point numbers, returning an error if division by zero occurs.
/// follows Python's floor division and modulo rules.
fn checked_floor_div_float(lhs: f64, rhs: f64) -> Result<(f64, f64)> {
    if rhs == 0.0 {
        return Err(Error::DivisionByZero("Division by zero in floor divmod".into()));
    }
    let q = (lhs / rhs).floor();
    let mut r = lhs % rhs;
    if r != 0.0 && (r < 0.0) != (rhs < 0.0) {
        r += rhs;
    }
    Ok((q, r))
}

/// Computes a Python-style remainder and reports invalid operands.
fn modulo_values(left: EvalValue, right: EvalValue) -> Result<EvalValue> {
    left.try_mod(&right)
}

/// Applies one bitwise operation to two integer operands.
fn bitwise_binary(
    left: EvalValue,
    right: EvalValue,
    symbol: &str,
    operation: impl FnOnce(i64, i64) -> i64,
    constraint: Option<&dyn Fn(i64, i64) -> bool>,
) -> Result<EvalValue> {
    let left = if let EvalValue::Bool(val) = left {
        EvalValue::Int(if val { 1 } else { 0 })
    } else {
        left
    };
    let right = if let EvalValue::Bool(val) = right {
        EvalValue::Int(if val { 1 } else { 0 })
    } else {
        right
    };
    let (EvalValue::Int(left), EvalValue::Int(right)) = (&left, &right) else {
        bail!(Type,
            "Cannot apply bitwise operator {symbol} to {} and {}: two integers are required",
            left.diagnostic(),
            right.diagnostic()
        )
    };
    if let Some(constraint) = constraint {
        if !constraint(*left, *right) {
            bail!(InvalidArgument,
                "Values {} and {} do not satisfy the constraint for bitwise operator {symbol}",
                left,
                right
            )
        }
    }
    Ok(EvalValue::Int(operation(*left, *right)))
}

/// Compares evaluated values using formula-language equality semantics.
fn values_equal(left: &EvalValue, right: &EvalValue) -> bool {
    left == right
}

/// Orders compatible evaluated values for comparison operators.
fn compare_values(left: &EvalValue, right: &EvalValue) -> Result<Ordering> {
    left.partial_cmp(right).ok_or_else(|| {
        error!(Type,
            "Cannot compare {} and {}: these types have no common ordering",
            left.diagnostic(),
            right.diagnostic()
        )
    })
}

/// Tests membership using formula-language equality semantics.
fn contains_value(container: &EvalValue, needle: &EvalValue) -> Result<bool> {
    match container {
        EvalValue::Array(values) => Ok(values.iter().any(|value| values_equal(value, needle))),
        EvalValue::String(value) => match needle {
            EvalValue::String(needle) => Ok(value.contains(needle.as_ref())),
            _ => bail!(Type,
                "Cannot search for {} in {}: a string can only contain another string",
                needle.diagnostic(),
                container.diagnostic()
            ),
        },
        EvalValue::Object(values) => {
            Ok(values.contains_key(&EvalKey(needle.clone())))
        },
        _ => bail!(Type,
            "Cannot search for {} in {}: the `in` operator requires a list, string, or dictionary as its container",
            needle.diagnostic(),
            container.diagnostic()
        ),
    }
}

/// Returns the current value except in the case it is a formula string, in which case it is parsed and transformed into a no argument function.
/// Only considers formulas strings that are fully wrapped in `${...}`.
pub fn value_or_formula(
    value: EvalValue,
) -> Result<EvalValue> {
    match value {
        EvalValue::String(s) => {
            match fully_wrapped_formula(&s)  {
                None => Ok(EvalValue::String(s)),
                Some(inner) => {
                    let expr = Arc::from(strip_formula_dollars(inner).as_str());
                    let tokens = Tokenizer::new(&expr)
                        .tokenize()
                        .with_context(|| format!("Lexical error in formula '{expr}'"))?;
                    let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expr}'"))?;
                    Ok(EvalValue::Func(Arc::new(Function::User(FormulaClosure { 
                        definition: FormulaFunction::new(None, Arc::from(ast)), 
                        captures: IndexMap::new().into(), 
                    }))))
                },
            }
        },
        _ => Ok(value),
    }
}

/// Split a string into a vector of alternating literal and formula segments, preserving the original text.
/// and returns a function that will evaluate the formula segments and concatenate the results with the literal segments.
/// Or returns a str if there are no formula segments.
pub fn split_fmt_str(text: &str) -> Result<EvalValue>{
    let mut segments = Vec::new();
    let chars = text.chars().collect::<Vec<_>>();
    let mut current_segment = String::new();
    let mut index = 0;

    while index < chars.len() {
        if chars[index] != '$' {
            current_segment.push(chars[index]);
            index += 1;
            continue;
        }

        if chars.get(index + 1) == Some(&'$') {
            current_segment.push('$');
            index += 2;
            continue;
        }

        if chars.get(index + 1) == Some(&'{') {
            let Some(end) = find_formula_end(&chars, index + 2) else {
                current_segment.push('$');
                index += 1;
                continue;
            };
            let expression: String = chars[index + 2..end].iter().collect();
            let expression = strip_formula_dollars(&expression);
            
            if !current_segment.is_empty() {
                segments.push(EvalValue::String(Arc::from(current_segment)));
                current_segment = String::new();
            }
            let tokens = Tokenizer::new(&expression)
                .tokenize()
                .with_context(|| format!("Lexical error in formula '{expression}'"))?;
            let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expression}'"))?;
            segments.push(EvalValue::Func(Arc::new(Function::User(FormulaClosure {
                definition: FormulaFunction::new(None, Arc::from(ast)),
                captures: IndexMap::new().into(),
            }))));

            index = end + 1;
            continue;
        }

        let mut end = index + 1;
        while end < chars.len() && is_word(chars[end]) {
            end += 1;
        }
        if end == index + 1 {
            current_segment.push('$');
            index += 1;
            continue;
        }

        let name: String = chars[index + 1..end].iter().collect();
        let formulastr = format!("{name}");
        let tokens = Tokenizer::new(&formulastr)
            .tokenize()
            .with_context(|| format!("Lexical error in formula '{formulastr}'"))?;
        let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{formulastr}'"))?;
        let func = EvalValue::Func(Arc::new(Function::User(FormulaClosure {
            definition: FormulaFunction::new(None, Arc::from(ast)),
            captures: IndexMap::new().into(),
        })));
        if !current_segment.is_empty() {
            segments.push(EvalValue::String(Arc::from(current_segment)));
            current_segment = String::new();
        }
        segments.push(func);
        index = end;
    }

    if !current_segment.is_empty() {
        segments.push(EvalValue::String(Arc::from(current_segment)));
    }

    if segments.iter().all(|s| if let EvalValue::String(_) = s {true} else {false}) {
        let concatenated = segments.iter().map(|s| if let EvalValue::String(s) = s {s.clone()} else {Arc::from("")}).collect::<Vec<_>>().join("");
        //println!("Resolved string: {}", concatenated);
        Ok(EvalValue::String(Arc::from(concatenated)))
    } else {
        if segments.len() == 1 { // If there is only one segment, return it directly without creating a function.
            //println!("Resolved single segment: {}", segments[0]);
            return Ok(segments[0].clone());
        }
        let segments = EvalValue::Array(Arc::from(segments));
        let body = Expr::Call(
            Arc::new(Expr::Get(
                Arc::new(Expr::Literal(segments)),
                "fmt".into(),
            )),
            Arc::from([]),
        );
        let func = EvalValue::Func(Arc::new(Function::User(FormulaClosure {
            definition: FormulaFunction::new(None, Arc::from(body)),
            captures: IndexMap::new().into(),
        })));
        //println!("Resolved function: {}", func);
        Ok(func)
    }
}

/// The member named after a dot in `value.member`: an identifier (`stats.hp`) or a
/// non-negative integer literal (`pair.0`).
#[derive(Clone, Debug, PartialEq)]
pub enum Index {
    /// A numeric member, `list.0`: indexes a list or string, or looks up an integer dictionary key.
    Int(i64),
    /// A named member, `dict.key`: looks up a string key, or a method of the value's type.
    String(Arc<str>),
}

/// Writes the member as it appears after the dot.
impl std::fmt::Display for Index {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Index::Int(i) => write!(f, "{}", i),
            Index::String(s) => write!(f, "{}", s),
        }
    }
}
/// A named member.
impl From<&str> for Index {
    fn from(s: &str) -> Self {
        Index::String(Arc::from(s))
    }
}
/// A named member.
impl From<String> for Index {
    fn from(s: String) -> Self {
        Index::String(Arc::from(s))
    }
}
/// A numeric member.
impl From<i64> for Index {
    fn from(i: i64) -> Self {
        Index::Int(i)
    }
}

/// Abstract syntax tree node for a parsed formula expression.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A constant: number, string, boolean, `null`, or a value folded in by the host.
    Literal(EvalValue),
    /// A name looked up in the environment when evaluated.
    Variable(Arc<str>),
    /// Anonymous user-defined function created by `fn ... -> ...`.
    Function(FormulaFunction),
    /// `let pattern = value, ... for body`: evaluates each binding in order (later bindings
    /// see earlier ones), then the body in the extended scope.
    Let {
        bindings: Arc<[(BindingPattern, Expr)]>,
        body: Arc<Expr>,
    },
    /// A list literal, `[a, b, c]`.
    Array(Arc<[Expr]>),
    /// A dictionary literal, `{key: value, ...}`. Keys are expressions, evaluated in order.
    Object(Arc<[(Expr, Expr)]>),
    /// `[value for pattern in iterable if filter]`.
    ListComprehension {
        value: Arc<Expr>,
        comprehension: Comprehension,
    },
    /// `{key: value for pattern in iterable if filter}`.
    ObjectComprehension {
        key: Arc<Expr>,
        value: Arc<Expr>,
        comprehension: Comprehension,
    },
    /// A prefix operator applied to an operand: `-x`, `not x`, `~x`, `+x`.
    Unary(UnaryOperator, Arc<Expr>),
    /// An infix operator. `and`, `or` and `??` short-circuit; the others evaluate both sides.
    Binary(Arc<Expr>, BinaryOperator, Arc<Expr>),
    /// A chain of comparisons such as `0 <= x < 10`, which means `0 <= x and x < 10` with each
    /// operand evaluated once and evaluation stopping at the first false comparison.
    CompareChain(Arc<Expr>, Arc<[(BinaryOperator, Expr)]>),
    /// `then_expression if condition else else_expression`. Only the chosen branch is evaluated.
    Ternary {
        then_expression: Arc<Expr>,
        condition: Arc<Expr>,
        else_expression: Arc<Expr>,
    },
    /// A call, `callee(arguments...)`. When the callee is a method looked up with `.`
    /// (`list.map(f)`), the receiver is passed as the first argument.
    Call(Arc<Expr>, Arc<[Expr]>),
    /// Member access with a dot, `value.member`. See [`EvalValue::get_member`].
    Get(Arc<Expr>, Index),
    /// Indexing with brackets, `value[expression]`: list and string positions (negative ones
    /// count from the end) or dictionary keys of any type.
    Index(Arc<Expr>, Arc<Expr>),
    /// `value[start:end:step]`, with Python's slicing rules. Every part is optional.
    Slice {
        object: Arc<Expr>,
        start: Option<Arc<Expr>>,
        end: Option<Arc<Expr>>,
        step: Option<Arc<Expr>>,
    },
    /// `_` in expression position: a placeholder that [`Expr::replace_joker`] substitutes.
    /// Evaluating it directly is an error ([`Error::InvalidJoker`]).
    Joker,
}

/// Serde-friendly representation of member access keys, used in [`ExprSerializer::Get`].
/// Can be either an integer index or a string member name.
#[derive(Debug, Clone, Serialize)]
pub enum AccessSerializer {
    Index(i64),
    Member(String),
}

/// Also accepts the format saved before `AccessSerializer` existed, where the member was
/// a plain string. The parser only produces numeric members for `value.0`, so a string of
/// digits there always meant an index.
impl<'de> Deserialize<'de> for AccessSerializer {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        enum Tagged {
            Index(i64),
            Member(String),
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Stored {
            Legacy(String),
            Tagged(Tagged),
        }
        Ok(match Stored::deserialize(deserializer)? {
            Stored::Legacy(name) => match name.parse::<i64>() {
                Ok(index) if name.bytes().all(|b| b.is_ascii_digit()) => Self::Index(index),
                _ => Self::Member(name),
            },
            Stored::Tagged(Tagged::Index(index)) => Self::Index(index),
            Stored::Tagged(Tagged::Member(name)) => Self::Member(name),
        })
    }
}

/// Serde-friendly mirror of [`Expr`], used to save parsed formulas (for example closures
/// stored in a value) and load them back without reparsing.
///
/// Shared `Arc` children become boxes, and literals use [`EvalValueSerializer`]. Each
/// variant has the same meaning as the [`Expr`] variant of the same name.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ExprSerializer {
    Literal(EvalValueSerializer),
    Variable(String),
    /// Anonymous user-defined function created by `fn ... -> ...`.
    Function(FormulaFunctionSerializer),
    Let {
        bindings: Box<[(BindingPattern, ExprSerializer)]>,
        body: Box<ExprSerializer>,
    },
    Array(Box<[ExprSerializer]>),
    Object(Box<[(ExprSerializer, ExprSerializer)]>),
    ListComprehension {
        value: Box<ExprSerializer>,
        comprehension: ComprehensionSerializer,
    },
    ObjectComprehension {
        key: Box<ExprSerializer>,
        value: Box<ExprSerializer>,
        comprehension: ComprehensionSerializer,
    },
    Unary(UnaryOperator, Box<ExprSerializer>),
    Binary(Box<ExprSerializer>, BinaryOperator, Box<ExprSerializer>),
    CompareChain(Box<ExprSerializer>, Box<[(BinaryOperator, ExprSerializer)]>),
    Ternary {
        then_expression: Box<ExprSerializer>,
        condition: Box<ExprSerializer>,
        else_expression: Box<ExprSerializer>,
    },
    Call(Box<ExprSerializer>, Box<[ExprSerializer]>),
    Get(Box<ExprSerializer>, AccessSerializer),
    Index(Box<ExprSerializer>, Box<ExprSerializer>),
    Slice {
        object: Box<ExprSerializer>,
        start: Option<Box<ExprSerializer>>,
        end: Option<Box<ExprSerializer>>,
        step: Option<Box<ExprSerializer>>,
    },
    Joker,
}
/// Converts an expression tree, recursively. This copies the whole tree.
impl From<&Expr> for ExprSerializer {
    fn from(value: &Expr) -> Self {
        match value {
            Expr::Literal(val) => Self::Literal(EvalValueSerializer::from(val)),
            Expr::Variable(name) => Self::Variable(name.to_string()),
            Expr::Function(func) => Self::Function(FormulaFunctionSerializer::from(func)),
            Expr::Let { bindings, body } => Self::Let {
                bindings: bindings
                    .iter()
                    .map(|(name, value)| (name.clone(), ExprSerializer::from(value)))
                    .collect(),
                body: Box::new(ExprSerializer::from(body.as_ref())),
            },
            Expr::Array(values) => Self::Array(values.iter().map(ExprSerializer::from).collect()),
            Expr::Object(entries) => Self::Object(
                entries
                    .iter()
                    .map(|(key, value)| (ExprSerializer::from(key), ExprSerializer::from(value)))
                    .collect(),
            ),
            Expr::ListComprehension { value, comprehension } => Self::ListComprehension {
                value: Box::new(ExprSerializer::from(value.as_ref())),
                comprehension: ComprehensionSerializer::from(comprehension),
            },
            Expr::ObjectComprehension { key, value, comprehension } => Self::ObjectComprehension {
                key: Box::new(ExprSerializer::from(key.as_ref())),
                value: Box::new(ExprSerializer::from(value.as_ref())),
                comprehension: ComprehensionSerializer::from(comprehension),
            },
            Expr::Unary(op, value) => Self::Unary(*op, Box::new(ExprSerializer::from(value.as_ref()))),
            Expr::Binary(left, op, right) => Self::Binary(
                Box::new(ExprSerializer::from(left.as_ref())),
                *op,
                Box::new(ExprSerializer::from(right.as_ref())),
            ),
            Expr::CompareChain(first, comparisons) => Self::CompareChain(
                Box::new(ExprSerializer::from(first.as_ref())),
                comparisons
                    .iter()
                    .map(|(op, value)| (*op, ExprSerializer::from(value)))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
            Expr::Ternary { then_expression, condition, else_expression } => Self::Ternary {
                then_expression: Box::new(ExprSerializer::from(then_expression.as_ref())),
                condition: Box::new(ExprSerializer::from(condition.as_ref())),
                else_expression: Box::new(ExprSerializer::from(else_expression.as_ref())),
            },
            Expr::Call(callee, arguments) => Self::Call(
                Box::new(ExprSerializer::from(callee.as_ref())),
                arguments.iter().map(|arg| ExprSerializer::from(arg)).collect(),
            ),
            Expr::Get(object, key) => {
                let key = match key {
                    Index::Int(idx) => AccessSerializer::Index(*idx),
                    Index::String(name) => AccessSerializer::Member(name.to_string()),
                };
                Self::Get(Box::new(ExprSerializer::from(object.as_ref())), key)
            },
            Expr::Index(object, index) => Self::Index(
                Box::new(ExprSerializer::from(object.as_ref())),
                Box::new(ExprSerializer::from(index.as_ref())),
            ),
            Expr::Slice { object, start, end, step } => Self::Slice {
                object: Box::new(Self::from(object.as_ref())),
                start: start.as_ref().map(|expr| Box::new(Self::from(expr.as_ref()))),
                end: end.as_ref().map(|expr| Box::new(Self::from(expr.as_ref()))),
                step: step.as_ref().map(|expr| Box::new(Self::from(expr.as_ref()))),
            },
            Expr::Joker => Self::Joker,
        }
    }
}
/// Rebuilds an expression tree. A variable named `_` is restored as [`Expr::Joker`].
///
/// # Errors
///
/// Fails when a literal contains a built-in function that is no longer registered.
impl TryFrom<ExprSerializer> for Expr {
    type Error = crate::err::Error;
    fn try_from(value: ExprSerializer) -> Result<Self, Self::Error> {
        match value {
            ExprSerializer::Literal(val) => Ok(Self::Literal(EvalValue::try_from(val)?)),
            ExprSerializer::Variable(name) if name == "_" => Ok(Self::Joker),
            ExprSerializer::Variable(name) if EvalType::from_name(&name).is_some() => {
                Ok(Self::Literal(EvalValue::Type(EvalType::from_name(&name).unwrap())))
            }
            ExprSerializer::Variable(name) => Ok(Self::Variable(Arc::from(name))),
            ExprSerializer::Function(func) => Ok(Self::Function(FormulaFunction::try_from(func)?)),
            ExprSerializer::Let { bindings, body } => Ok(Self::Let {
                bindings: bindings
                    .into_vec()
                    .into_iter()
                    .map(|(name, value)| Ok((name, Expr::try_from(value)?)))
                    .collect::<Result<Vec<_>, crate::err::Error>>()?
                    .into(),
                body: Arc::new(Expr::try_from(*body)?),
            }),
            ExprSerializer::Array(values) => Ok(Self::Array(values.into_vec().into_iter().map(|expr| Expr::try_from(expr)).collect::<Result<Vec<_>, _>>()?.into())),
            ExprSerializer::Object(entries) => Ok(Self::Object(
                entries
                    .into_vec()
                    .into_iter()
                    .map(|(key, value)| Ok((Expr::try_from(key)?, Expr::try_from(value)?)))
                    .collect::<Result<Vec<(Expr, Expr)>, crate::err::Error>>()?
                    .into(),
            )),
            ExprSerializer::ListComprehension { value, comprehension } => Ok(Self::ListComprehension {
                value: Arc::new(Expr::try_from(*value)?),
                comprehension: Comprehension::try_from(comprehension)?,
            }),
            ExprSerializer::ObjectComprehension { key, value, comprehension } => Ok(Self::ObjectComprehension {
                key: Arc::new(Expr::try_from(*key)?),
                value: Arc::new(Expr::try_from(*value)?),
                comprehension: Comprehension::try_from(comprehension)?,
            }),
            ExprSerializer::Unary(op, value) => Ok(Self::Unary(op, Arc::new(Expr::try_from(*value)?))),
            ExprSerializer::Binary(left, op, right) => Ok(Self::Binary(
                Arc::new(Expr::try_from(*left)?),
                op,
                Arc::new(Expr::try_from(*right)?),
            )),
            ExprSerializer::CompareChain(first, comparisons) => Ok(Self::CompareChain(
                Arc::new(Expr::try_from(*first)?),
                comparisons
                    .into_vec()
                    .into_iter()
                    .map(|(op, value)| Ok((op, Expr::try_from(value)?)))
                    .collect::<Result<Vec<_>, crate::err::Error>>()?
                    .into(),
            )),
            ExprSerializer::Ternary { then_expression, condition, else_expression } => Ok(Self::Ternary {
                then_expression: Arc::new(Expr::try_from(*then_expression)?),
                condition: Arc::new(Expr::try_from(*condition)?),
                else_expression: Arc::new(Expr::try_from(*else_expression)?),
            }),
            ExprSerializer::Call(callee, arguments) => Ok(Self::Call(
                Arc::new(Expr::try_from(*callee)?),
                arguments.into_vec().into_iter().map(|expr| Expr::try_from(expr)).collect::<Result<Vec<_>>>()?.into(),
            )),
            ExprSerializer::Get(object, key) => {
                let key = match key {
                    AccessSerializer::Member(name) => Index::String(name.into()),
                    AccessSerializer::Index(idx) => Index::Int(idx),
                };
                Ok(Self::Get(Arc::new(Expr::try_from(*object)?), key))
            },
            ExprSerializer::Index(object, index) => Ok(Self::Index(
                Arc::new(Expr::try_from(*object)?),
                Arc::new(Expr::try_from(*index)?),
            )),
            ExprSerializer::Slice { object, start, end, step } => Ok(Self::Slice {
                object: Arc::new(Self::try_from(*object)?),
                start: start.map(|expr| Self::try_from(*expr).map(Arc::new)).transpose()?,
                end: end.map(|expr| Self::try_from(*expr).map(Arc::new)).transpose()?,
                step: step.map(|expr| Self::try_from(*expr).map(Arc::new)).transpose()?,
            }),
            ExprSerializer::Joker => Ok(Self::Joker),
        }
    }
}

/// Stores the shared loop clause used by list and dictionary comprehensions.
#[derive(Clone, Debug, PartialEq)]
pub struct Comprehension {
    /// The loop variables, `x` or `k, v`, possibly destructuring patterns.
    targets: Arc<[BindingPattern]>,
    /// What is iterated over: a list, a dictionary or a string.
    iterable: Arc<Expr>,
    /// The optional `if` condition; rows for which it is falsy are skipped.
    filter: Option<Arc<Expr>>,
}

impl Comprehension {
    /// Returns a new `Comprehension` with all joker expressions replaced by the given `replacement`.
    /// The replacement is applied recursively to the iterable and filter expressions.
    fn replace_joker(&self, replacement: &Expr) -> ReplaceJokerResult<Self> {
        let new_iterable = self.iterable.replace_joker_inner(replacement);
        let new_filter = self.filter.as_ref().map(|f| f.replace_joker_inner(replacement));
        match (new_iterable, new_filter) {
            (ReplaceJokerResult::Unchanged, None) | (ReplaceJokerResult::Unchanged, Some(ReplaceJokerResult::Unchanged)) => { ReplaceJokerResult::Unchanged },
            (ReplaceJokerResult::Replaced(new_iterable), None) => {
                ReplaceJokerResult::Replaced(Self {
                    targets: self.targets.clone(),
                    iterable: Arc::new(new_iterable),
                    filter: None,
                })
            },
            (ReplaceJokerResult::Replaced(new_iterable), Some(ReplaceJokerResult::Replaced(new_filter))) => {
                ReplaceJokerResult::Replaced(Self {
                    targets: self.targets.clone(),
                    iterable: Arc::new(new_iterable),
                    filter: Some(Arc::new(new_filter)),
                })
            }
            (ReplaceJokerResult::Unchanged, Some(ReplaceJokerResult::Replaced(new_filter))) => {
                ReplaceJokerResult::Replaced(Self {
                    targets: self.targets.clone(),
                    iterable: self.iterable.clone(),
                    filter: Some(Arc::new(new_filter)),
                })
            }
            (ReplaceJokerResult::Replaced(new_iterable), Some(ReplaceJokerResult::Unchanged)) => {
                ReplaceJokerResult::Replaced(Self {
                    targets: self.targets.clone(),
                    iterable: Arc::new(new_iterable),
                    filter: self.filter.clone(),
                })
            }
        }
    }
}
/// Serde-friendly mirror of [`Comprehension`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComprehensionSerializer {
    targets: Box<[BindingPattern]>,
    iterable: Box<ExprSerializer>,
    filter: Option<Box<ExprSerializer>>,
}
/// Converts the clause and its expressions.
impl From<&Comprehension> for ComprehensionSerializer {
    fn from(value: &Comprehension) -> Self {
        Self {
            targets: value.targets.iter().cloned().collect(),
            iterable: Box::new(ExprSerializer::from(value.iterable.as_ref())),
            filter: value.filter.as_ref().map(|expr| Box::new(ExprSerializer::from(expr.as_ref()))),
        }
    }
}
/// Rebuilds the clause.
///
/// # Errors
///
/// Fails when one of its expressions cannot be rebuilt (see [`ExprSerializer`]).
impl TryFrom<ComprehensionSerializer> for Comprehension {
    type Error = crate::err::Error;
    fn try_from(value: ComprehensionSerializer) -> Result<Self, Self::Error> {
        Ok(Self {
            targets: value.targets.into(),
            iterable: Arc::new(Expr::try_from(*value.iterable)?),
            filter: value.filter.map(|expr| Ok::<Arc<Expr>, crate::err::Error>(Arc::new(Expr::try_from(*expr)?))).transpose()?,
        })
    }
}

impl FormulaFunction {
    /// Returns the distinct free names referenced by this function, in source traversal order.
    fn free_variables(&self) -> IndexSet<Arc<str>> {
        let mut bound = IndexSet::new();
        bound.insert("args".into());
        if let Some(parameters) = &self.parameters {
            for pattern in parameters.iter() { pattern.collect_names(&mut bound); }
        }
        let mut free = IndexSet::new();
        self.body.collect_free_variables(&bound, &mut free);
        free
    }
}

/// Result of a joker replacement that avoids copying unchanged subtrees: only the path from
/// the root to a replaced joker is rebuilt, and every other subtree is shared.
enum ReplaceJokerResult<T> {
    /// At least one joker was replaced; this is the rebuilt node.
    Replaced(T),
    /// No joker in this subtree; the caller keeps (and shares) the original node.
    Unchanged,
}

impl Expr {
    /// Traverses an expression and records names not bound by its surrounding lexical scopes.
    fn collect_free_variables(
        &self,
        bound: &IndexSet<Arc<str>>,
        free: &mut IndexSet<Arc<str>>,
    ) {
        match self {
            Self::Literal(_) => {}
            Self::Variable(name) => {
                if name.as_ref() != "_" && EvalType::from_name(name).is_none() && !bound.contains(name) {
                    free.insert(name.clone());
                }
            }
            Self::Function(function) => {
                // Keep the outer scope visible while introducing the nested function's own
                // parameters. This lets an outer closure retain values needed only by a child.
                let mut nested_bound = bound.clone();
                nested_bound.insert("args".into());
                if let Some(parameters) = &function.parameters {
                    for pattern in parameters.iter() { pattern.collect_names(&mut nested_bound); }
                }
                function
                    .body
                    .collect_free_variables(&nested_bound, free);
            }
            Self::Let { bindings, body } => {
                let mut local_bound = bound.clone();
                for (name, value) in bindings.iter() {
                    value.collect_free_variables(&local_bound, free);
                    name.collect_names(&mut local_bound);
                }
                body.collect_free_variables(&local_bound, free);
            }
            Self::Array(values) => {
                for value in values.iter() {
                    value.collect_free_variables(bound, free);
                }
            }
            Self::Object(entries) => {
                for (key, value) in entries.iter() {
                    key.collect_free_variables(bound, free);
                    value.collect_free_variables(bound, free);
                }
            }
            Self::ListComprehension {
                value,
                comprehension,
            } => {
                comprehension
                    .iterable
                    .collect_free_variables(bound, free);
                let mut local_bound = bound.clone();
                for pattern in comprehension.targets.iter() {
                    pattern.collect_names(&mut local_bound);
                }
                if let Some(filter) = &comprehension.filter {
                    filter.collect_free_variables(&local_bound, free);
                }
                value.collect_free_variables(&local_bound, free);
            }
            Self::ObjectComprehension {
                key,
                value,
                comprehension,
            } => {
                comprehension
                    .iterable
                    .collect_free_variables(bound, free);
                let mut local_bound = bound.clone();
                for pattern in comprehension.targets.iter() {
                    pattern.collect_names(&mut local_bound);
                }
                if let Some(filter) = &comprehension.filter {
                    filter.collect_free_variables(&local_bound, free);
                }
                key.collect_free_variables(&local_bound, free);
                value.collect_free_variables(&local_bound, free);
            }
            Self::Unary(_, value) => value.collect_free_variables(bound, free),
            Self::Binary(left, _, right) => {
                left.collect_free_variables(bound, free);
                right.collect_free_variables(bound, free);
            }
            Self::CompareChain(first, comparisons) => {
                first.collect_free_variables(bound, free);
                for (_, value) in comparisons.iter() {
                    value.collect_free_variables(bound, free);
                }
            }
            Self::Ternary {
                then_expression,
                condition,
                else_expression,
            } => {
                then_expression.collect_free_variables(bound, free);
                condition.collect_free_variables(bound, free);
                else_expression.collect_free_variables(bound, free);
            }
            Self::Call(callee, arguments) => {
                callee.collect_free_variables(bound, free);
                for argument in arguments.iter() {
                    argument.collect_free_variables(bound, free);
                }
            }
            Self::Get(object, _) => object.collect_free_variables(bound, free),
            Self::Index(object, index) => {
                object.collect_free_variables(bound, free);
                index.collect_free_variables(bound, free);
            }
            Self::Slice { object, start, end, step } => {
                object.collect_free_variables(bound, free);
                for expr in [start, end, step].into_iter().flatten() {
                    expr.collect_free_variables(bound, free);
                }
            }
            Self::Joker => {},
        }
    }

    /// Returns a new `Expr` with all joker expressions replaced by the given `replacement`.
    /// The replacement is applied recursively to all sub-expressions.
    /// 
    pub fn replace_joker(&self, replacement: &Self) -> Self {
        match self.replace_joker_inner(replacement) {
            ReplaceJokerResult::Replaced(expr) => expr,
            ReplaceJokerResult::Unchanged => self.clone(),
        }
    }
    /// Recursive worker of [`replace_joker`](Self::replace_joker). Function bodies and
    /// comprehension clauses are searched too.
    fn replace_joker_inner(&self, replacement: &Self) -> ReplaceJokerResult<Self> {
        match self {
            Self::Joker => {
                ReplaceJokerResult::Replaced(replacement.clone())
            }
            Expr::Literal(_) => {ReplaceJokerResult::Unchanged},
            Expr::Variable(var) if var.as_ref() == "_" => {
                ReplaceJokerResult::Replaced(replacement.clone())
            },
            Expr::Variable(_) => { ReplaceJokerResult::Unchanged },
            Expr::Function(formula_function) => {
                let new_formula_function = formula_function.replace_joker(replacement);
                match new_formula_function {
                    ReplaceJokerResult::Replaced(new_formula_function) => ReplaceJokerResult::Replaced(Self::Function(new_formula_function)),
                    ReplaceJokerResult::Unchanged => ReplaceJokerResult::Unchanged,
                }
            },
            Expr::Let { bindings, body } => {
                let new_bindings: Vec<ReplaceJokerResult<Expr>> = bindings.iter().map(|(_, value)| value.replace_joker_inner(replacement)).collect();
                let binding_unchanged = new_bindings.iter().all(|value| matches!(value, ReplaceJokerResult::Unchanged));
                let new_body = body.replace_joker_inner(replacement);
                match (binding_unchanged, new_body) {
                    (true, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (true, ReplaceJokerResult::Replaced(new_body)) => ReplaceJokerResult::Replaced(Expr::Let { body: Arc::new(new_body), bindings: bindings.clone() }),
                    (false, new_body) => {
                        let replacement_bindings = new_bindings.into_iter().enumerate().map(|(index, value)| match value {
                            ReplaceJokerResult::Replaced(new_value) => (bindings[index].0.clone(), new_value),
                            ReplaceJokerResult::Unchanged => (bindings[index].0.clone(), bindings[index].1.clone()),
                        }).collect::<Arc<[(BindingPattern, Expr)]>>();
                        if let ReplaceJokerResult::Replaced(new_body) = new_body {
                            ReplaceJokerResult::Replaced(Expr::Let { body: Arc::new(new_body), bindings: replacement_bindings })
                        } else {
                            ReplaceJokerResult::Replaced(Expr::Let { body: body.clone(), bindings: replacement_bindings })
                        }
                    },
                }
            },
            Expr::Array(exprs) => {
                let new_exprs: Vec<ReplaceJokerResult<Expr>> = exprs.iter().map(|expr| expr.replace_joker_inner(replacement)).collect();
                let unchanged = new_exprs.iter().all(|expr| matches!(expr, ReplaceJokerResult::Unchanged));
                if unchanged {
                    ReplaceJokerResult::Unchanged
                } else {
                    let replaced_exprs = new_exprs.into_iter().enumerate().map(|(index, expr)| match expr {
                        ReplaceJokerResult::Replaced(new_expr) => new_expr,
                        ReplaceJokerResult::Unchanged => exprs[index].clone(), // This line may need adjustment to correctly clone the original expression
                    }).collect::<Arc<[Expr]>>();
                    ReplaceJokerResult::Replaced(Expr::Array(replaced_exprs))
                }
            },
            Expr::Object(items) => {
                let new_items: Vec<(ReplaceJokerResult<Expr>, ReplaceJokerResult<Expr>)> = items.iter().map(|(key, value)| (key.replace_joker_inner(replacement), value.replace_joker_inner(replacement))).collect();
                let unchanged = new_items.iter().all(|(key, value)| matches!(key, ReplaceJokerResult::Unchanged) && matches!(value, ReplaceJokerResult::Unchanged));
                if unchanged {
                    ReplaceJokerResult::Unchanged
                } else {
                    let replaced_items = new_items.into_iter().enumerate().map(|(index, (key, value))| {
                        let key = match key {
                            ReplaceJokerResult::Replaced(new_key) => new_key,
                            ReplaceJokerResult::Unchanged => items[index].0.clone(),
                        };
                        let value = match value {
                            ReplaceJokerResult::Replaced(new_value) => new_value,
                            ReplaceJokerResult::Unchanged => items[index].1.clone(),
                        };
                        (key, value)
                    }).collect::<Arc<[(Expr, Expr)]>>();
                    ReplaceJokerResult::Replaced(Expr::Object(replaced_items))
                }
            },
            Expr::ListComprehension { value, comprehension } => {
                let new_value = value.replace_joker_inner(replacement);
                let new_comprehension = comprehension.replace_joker(replacement);
                match (new_value, new_comprehension) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::ListComprehension { value: value.clone(), comprehension: new_comprehension }),
                    (ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::ListComprehension { value: Arc::new(new_value), comprehension: comprehension.clone() }),
                    (ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::ListComprehension { value: Arc::new(new_value), comprehension: new_comprehension }),
                }
            },
            Expr::ObjectComprehension { key, value, comprehension } => {
                let new_key = key.replace_joker_inner(replacement);
                let new_value = value.replace_joker_inner(replacement);
                let new_comprehension = comprehension.replace_joker(replacement);
                match (new_key, new_value, new_comprehension) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::ObjectComprehension { key: key.clone(), value: value.clone(), comprehension: new_comprehension }),
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::ObjectComprehension { key: key.clone(), value: Arc::new(new_value), comprehension: comprehension.clone() }),
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::ObjectComprehension { key: key.clone(), value: Arc::new(new_value), comprehension: new_comprehension }),
                    (ReplaceJokerResult::Replaced(new_key), ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::ObjectComprehension { key: Arc::new(new_key), value: value.clone(), comprehension: comprehension.clone() }),
                    (ReplaceJokerResult::Replaced(new_key), ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::ObjectComprehension { key: Arc::new(new_key), value: value.clone(), comprehension: new_comprehension }),
                    (ReplaceJokerResult::Replaced(new_key), ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::ObjectComprehension { key: Arc::new(new_key), value: Arc::new(new_value), comprehension: comprehension.clone() }),
                    (ReplaceJokerResult::Replaced(new_key), ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::ObjectComprehension { key: Arc::new(new_key), value: Arc::new(new_value), comprehension: new_comprehension }),
                }
            },
            Expr::Unary(unary_operator, expr) => {
                let new_expr = expr.replace_joker_inner(replacement);
                match new_expr {
                    ReplaceJokerResult::Unchanged => ReplaceJokerResult::Unchanged,
                    ReplaceJokerResult::Replaced(new_expr) => ReplaceJokerResult::Replaced(Expr::Unary(*unary_operator, Arc::new(new_expr))),
                }
            },
            Expr::Binary(expr, binary_operator, expr1) => {
                let new_expr = expr.replace_joker_inner(replacement);
                let new_expr1 = expr1.replace_joker_inner(replacement);
                match (new_expr, new_expr1) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_expr1)) => ReplaceJokerResult::Replaced(Expr::Binary(expr.clone(), *binary_operator, Arc::new(new_expr1))),
                    (ReplaceJokerResult::Replaced(new_expr), ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::Binary(Arc::new(new_expr), *binary_operator, expr1.clone())),
                    (ReplaceJokerResult::Replaced(new_expr), ReplaceJokerResult::Replaced(new_expr1)) => ReplaceJokerResult::Replaced(Expr::Binary(Arc::new(new_expr), *binary_operator, Arc::new(new_expr1))),
                }
            },
            Expr::CompareChain(expr, items) => {
                let new_expr = expr.replace_joker_inner(replacement);
                let new_items: Vec<(BinaryOperator, ReplaceJokerResult<Expr>)> = items.iter().map(|(op, e)| (*op, e.replace_joker_inner(replacement))).collect();
                let items_unchanged = new_items.iter().all(|(_, e)| matches!(e, ReplaceJokerResult::Unchanged));
                match (new_expr, items_unchanged) {
                    (ReplaceJokerResult::Unchanged, true) => ReplaceJokerResult::Unchanged,
                    (ReplaceJokerResult::Replaced(new_expr), true) => ReplaceJokerResult::Replaced(Self::CompareChain(Arc::new(new_expr), items.clone())),
                    (new_expr, false) => {
                        let replaced_items = new_items.into_iter().enumerate().map(|(i, (op, e))| {
                            match e {
                                ReplaceJokerResult::Unchanged => (op, items[i].1.clone()),
                                ReplaceJokerResult::Replaced(new_e) => (op, new_e),
                            }
                        }).collect();
                        if let ReplaceJokerResult::Replaced(new_expr) = new_expr {
                            ReplaceJokerResult::Replaced(Self::CompareChain(Arc::new(new_expr), replaced_items))
                        } else {
                            ReplaceJokerResult::Replaced(Self::CompareChain(expr.clone(), replaced_items))
                        }
                    },
                }
            },
            Expr::Ternary { then_expression, condition, else_expression } => {
                let new_then_expression = then_expression.replace_joker_inner(replacement);
                let new_condition = condition.replace_joker_inner(replacement);
                let new_else_expression = else_expression.replace_joker_inner(replacement);
                match (new_then_expression, new_condition, new_else_expression) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (new_then, new_cond, new_else) => {
                        let then_expression = match new_then {
                            ReplaceJokerResult::Unchanged => then_expression.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        let condition = match new_cond {
                            ReplaceJokerResult::Unchanged => condition.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        let else_expression = match new_else {
                            ReplaceJokerResult::Unchanged => else_expression.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        ReplaceJokerResult::Replaced(Self::Ternary { then_expression, condition, else_expression })
                    }
                }
            },
            Expr::Call(expr, args) => {
                let new_expr = expr.replace_joker_inner(replacement);
                let new_args: Vec<ReplaceJokerResult<Expr>> = args.iter().map(|e| e.replace_joker_inner(replacement)).collect();
                let args_unchanged = new_args.iter().all(|e| matches!(e, ReplaceJokerResult::Unchanged));
                match (new_expr, args_unchanged) {
                    (ReplaceJokerResult::Unchanged, true) => ReplaceJokerResult::Unchanged,
                    (new_expr, args_unchanged) => {
                        let expr = match new_expr {
                            ReplaceJokerResult::Unchanged => expr.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        let args: Arc<[Expr]> = if args_unchanged {
                            args.clone().into()
                        } else {
                            new_args.into_iter().enumerate().map(|(i, a)| match a {
                            ReplaceJokerResult::Unchanged => args[i].clone(),
                            ReplaceJokerResult::Replaced(e) => e,
                            }).collect()
                        };
                        ReplaceJokerResult::Replaced(Self::Call(expr, args))
                    }
                }
            },
            Expr::Get(expr, index) => {
                let new_expr = expr.replace_joker_inner(replacement);
                match new_expr {
                    ReplaceJokerResult::Unchanged => ReplaceJokerResult::Unchanged,
                    ReplaceJokerResult::Replaced(e) => ReplaceJokerResult::Replaced(Self::Get(Arc::new(e), index.clone())),
                }
            },
            Expr::Index(expr, idx) => {
                let new_expr = expr.replace_joker_inner(replacement);
                let new_idx = idx.replace_joker_inner(replacement);
                match (new_expr, new_idx) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (new_expr, new_idx) => {
                        let expr = match new_expr {
                            ReplaceJokerResult::Unchanged => expr.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        let idx = match new_idx {
                            ReplaceJokerResult::Unchanged => idx.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        ReplaceJokerResult::Replaced(Self::Index(expr, idx))
                    }
                }
            },
            Expr::Slice { object, start, end, step } => {
                let new_object = object.replace_joker_inner(replacement);
                let new_start = start.as_ref().map(|s| s.replace_joker_inner(replacement));
                let new_end = end.as_ref().map(|e| e.replace_joker_inner(replacement));
                let new_step = step.as_ref().map(|s| s.replace_joker_inner(replacement));
                let start_unchanged = new_start.as_ref().map_or(true, |s| matches!(s, ReplaceJokerResult::Unchanged));
                let end_unchanged = new_end.as_ref().map_or(true, |e| matches!(e, ReplaceJokerResult::Unchanged));
                let step_unchanged = new_step.as_ref().map_or(true, |s| matches!(s, ReplaceJokerResult::Unchanged));
                let object_unchanged = matches!(new_object, ReplaceJokerResult::Unchanged);
                let unchanged = object_unchanged && start_unchanged && end_unchanged && step_unchanged;
                if unchanged {
                    return ReplaceJokerResult::Unchanged;
                }
                let object = match new_object {
                    ReplaceJokerResult::Unchanged => object.clone(),
                    ReplaceJokerResult::Replaced(e) => Arc::new(e),
                };
                let start = match new_start {
                    Some(ReplaceJokerResult::Unchanged) => start.clone(),
                    Some(ReplaceJokerResult::Replaced(e)) => Some(Arc::new(e)),
                    None => None,
                };
                let end = match new_end {
                    Some(ReplaceJokerResult::Unchanged) => end.clone(),
                    Some(ReplaceJokerResult::Replaced(e)) => Some(Arc::new(e)),
                    None => None,
                };
                let step = match new_step {
                    Some(ReplaceJokerResult::Unchanged) => step.clone(),
                    Some(ReplaceJokerResult::Replaced(e)) => Some(Arc::new(e)),
                    None => None,
                };
                ReplaceJokerResult::Replaced(Self::Slice { object, start, end, step })
            },
        }
    }
}

impl std::fmt::Display for Expr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Literal(val) => write!(f, "{val}"),
            Self::Variable(name) => write!(f, "{name}"),
            Self::Function(func) => write!(f, "fn {} -> ({})", func.parameters.as_ref().map_or("".to_string(), |params| format_patterns(params)), func.body),
            Self::Let {bindings, body} => {
                write!(f, "let {} for ({})",
                    bindings.iter().map(|(name, value)| format!("{name} = {value}")).collect::<Vec<_>>().join(", "),
                    body
                )
            },
            Self::Array(values) => {
                write!(f, "[{}]", values.iter().map(|value| format!("{value}")).collect::<Vec<_>>().join(", "))
            }
            Self::Object(entries) => {
                write!(f, "{{{}}}", entries.iter().map(|(key, value)| format!("{key}: {value}")).collect::<Vec<_>>().join(", "))
            },
            Self::ListComprehension { value, comprehension } => {
                write!(f, "[({}) for {} in ({}){}]",
                    value,
                    format_patterns(&comprehension.targets),
                    comprehension.iterable,
                    if let Some(filter) = &comprehension.filter {
                        format!(" if ({filter})")
                    } else {
                        "".to_string()
                    }
                )
            },
            Self::ObjectComprehension { key, value, comprehension } => {
                write!(f, "{{({}): ({}) for {} in ({}){}}}",
                    key,
                    value,
                    format_patterns(&comprehension.targets),
                    comprehension.iterable,
                    if let Some(filter) = &comprehension.filter {
                        format!(" if ({filter})")
                    } else {
                        "".to_string()
                    }
                )
            },
            Self::Unary(op, value) => {
                let op_str = match op {
                    UnaryOperator::Positive => "+",
                    UnaryOperator::Negative => "-",
                    UnaryOperator::Not => "!",
                    UnaryOperator::BitwiseNot => "~",
                };
                write!(f, "{op_str}({value})")
            },
            Self::Binary(left, op, right) => {
                let op_str = op.symbol();
                write!(f, "({left}) {op_str} ({right})")
            },
            Self::CompareChain(first, comparisons) => {
                write!(f, "({first})")?;
                for (op, value) in comparisons.iter() {
                    let op_str = op.symbol();
                    write!(f, " {op_str} ({value})")?;
                }
                Ok(())
            },
            Self::Ternary { then_expression, condition, else_expression } => {
                write!(f, "({then_expression}) if ({condition}) else ({else_expression})")
            },
            Self::Call(callee, arguments) => {
                write!(f, "({callee})({})", arguments.iter().map(|arg| format!("{arg}")).collect::<Vec<_>>().join(", "))
            },
            Self::Get(object, property) => {
                write!(f, "({object}).{property}")
            },
            Self::Index(object, index) => {
                write!(f, "({object})[{index}]")
            },
            Self::Slice { object, start, end, step } => {
                write!(f, "({object})[")?;
                if let Some(start) = start { write!(f, "{start}")?; }
                write!(f, ":")?;
                if let Some(end) = end { write!(f, "{end}")?; }
                if let Some(step) = step { write!(f, ":{step}")?; }
                write!(f, "]")
            },
            Self::Joker => {
                write!(f, "_")
            }
        }
    }
}

/// Lists unary operators supported by the formula language.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Copy)]
pub enum UnaryOperator {
    /// `+x`: requires a number and returns it unchanged.
    Positive,
    /// `-x`: arithmetic negation, checked for integer overflow.
    Negative,
    /// `not x` or `!x`: the opposite of the operand's truthiness, always a boolean.
    Not,
    /// `~x`: flips every bit of an integer.
    BitwiseNot,
}

/// Lists binary operators supported by the formula language.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Copy)]
pub enum BinaryOperator {
    /// `+`, see [`EvalValue::try_add`].
    Add,
    /// `-`, see [`EvalValue::try_sub`].
    Subtract,
    /// `*`, see [`EvalValue::try_mul`].
    Multiply,
    /// `/`, always a float; see [`EvalValue::try_div`].
    Divide,
    /// `//`, rounded towards negative infinity; see [`EvalValue::try_floor_div`].
    FloorDivide,
    /// `%`, see [`EvalValue::try_mod`].
    Modulo,
    /// `**`, right-associative (`2 ** 3 ** 2 == 2 ** 9`).
    Power,
    /// `==`, numeric across `int`, `float` and `bool`.
    Equal,
    /// `!=`, the negation of `==`.
    NotEqual,
    /// `<`. Comparing values without a common ordering is a type error.
    Less,
    /// `<=`.
    LessEqual,
    /// `>`.
    Greater,
    /// `>=`.
    GreaterEqual,
    /// `x in container`: an element of a list (by `==`), a substring of a string, or a key of a
    /// dictionary.
    In,
    /// `not in`, the negation of `in`.
    NotIn,
    /// `&` on integers.
    BitAnd,
    /// `^` on integers.
    BitXor,
    /// `|` on integers.
    BitOr,
    /// `and` / `&&`: short-circuits and returns one of its operands (the left one when it is
    /// falsy, else the right one), not necessarily a boolean.
    And,
    /// `or` / `||`: short-circuits and returns the left operand when it is truthy, else the
    /// right one.
    Or,
    /// `<<` on integers. The shift must be non-negative; bits shifted past the top are lost.
    LeftShift,
    /// `>>` on integers: arithmetic shift, which keeps the sign.
    RightShift,
    /// `>>>` on integers: logical shift, which fills with zeros as if the value were unsigned.
    LogicRightShift,
    /// `xor`: logical exclusive or of the operands' truthiness, always a boolean.
    Xor,
    /// `a ?? b`: `a` unless it is `null`, in which case `b`. Short-circuits, and unlike `or`,
    /// keeps falsy values such as `0` and `""`.
    Coalesce,
    /// `===`: equal *and* of the same type (`1 === 1.0` is false). See [`EvalValue::strict_eq`].
    StrictEqual,
    /// `!==`, the negation of `===`.
    StrictNotEqual,
}

impl BinaryOperator {
    /// Returns the source-language spelling used when an expression is serialized or shown
    /// in an error context. This must remain total because diagnostics must never panic.
    fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Subtract => "-",
            Self::Multiply => "*",
            Self::Divide => "/",
            Self::FloorDivide => "//",
            Self::Modulo => "%",
            Self::Power => "**",
            Self::Equal => "==",
            Self::NotEqual => "!=",
            Self::Less => "<",
            Self::LessEqual => "<=",
            Self::Greater => ">",
            Self::GreaterEqual => ">=",
            Self::In => "in",
            Self::NotIn => "not in",
            Self::BitAnd => "&",
            Self::BitXor => "^",
            Self::BitOr => "|",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Coalesce => "??",
            Self::LeftShift => "<<",
            Self::RightShift => ">>",
            Self::LogicRightShift => ">>>",
            Self::StrictEqual => "===",
            Self::StrictNotEqual => "!==",
        }
    }
}

/// Represents one lexical token emitted by the formula tokenizer.
#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    /// An integer literal, decimal or with a `0x`, `0o` or `0b` prefix.
    Int(i64),
    /// A float literal: digits, a dot and more digits (`1.5`). There is no exponent form,
    /// and both sides of the dot are required.
    Float(f64),
    /// A string literal with its escapes already processed.
    String(String),
    /// A name or keyword (`let`, `fn`, `if`, `in`, ...); the parser tells them apart.
    Identifier(String),
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    FloorSlash,
    Percent,
    Ampersand,
    AndAnd,
    Caret,
    Pipe,
    OrOr,
    Equal,
    EqualEqual,
    EqualEqualEqual,
    BangEqual,
    BangEqualEqual,
    Bang,
    QuestionQuestion,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    LeftParen,
    RightParen,
    LeftBracket,
    RightBracket,
    LeftBrace,
    RightBrace,
    Comma,
    Colon,
    Dot,
    Arrow,
    /// End of the input. Always the last token.
    End,
    Tilde,
    LeftShift,
    RightShift,
    LogicRightShift,
    /// A lone `_`.
    Joker,
}

/// Writes the token as it appears in source, for syntax error messages.
impl std::fmt::Display for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Token::Int(i) => write!(f, "{i}"),
            Token::Float(flt) => write!(f, "{flt}"),
            Token::String(s) => write!(f, "{s}"),
            Token::Identifier(ident) => write!(f, "{ident}"),
            Token::Plus => write!(f, "+"),
            Token::Minus => write!(f, "-"),
            Token::Star => write!(f, "*"),
            Token::StarStar => write!(f, "**"),
            Token::Slash => write!(f, "/"),
            Token::FloorSlash => write!(f, "//"),
            Token::Percent => write!(f, "%"),
            Token::Ampersand => write!(f, "&"),
            Token::AndAnd => write!(f, "&&"),
            Token::Caret => write!(f, "^"),
            Token::Pipe => write!(f, "|"),
            Token::OrOr => write!(f, "||"),
            Token::Equal => write!(f, "="),
            Token::EqualEqual => write!(f, "=="),
            Token::EqualEqualEqual => write!(f, "==="),
            Token::BangEqual => write!(f, "!="),
            Token::BangEqualEqual => write!(f, "!=="),
            Token::Bang => write!(f, "!"),
            Token::QuestionQuestion => write!(f, "??"),
            Token::Less => write!(f, "<"),
            Token::LessEqual => write!(f, "<="),
            Token::Greater => write!(f, ">"),
            Token::GreaterEqual => write!(f, ">="),
            Token::LeftParen => write!(f, "("),
            Token::RightParen => write!(f, ")"),
            Token::LeftBracket => write!(f, "["),
            Token::RightBracket => write!(f, "]"),
            Token::LeftBrace => write!(f, "{{"),
            Token::RightBrace => write!(f, "}}"),
            Token::Comma => write!(f, ","),
            Token::Colon => write!(f, ":"),
            Token::Dot => write!(f, "."),
            Token::Arrow => write!(f, "->"),
            Token::End => write!(f, "<end>"),
            Token::Tilde => write!(f, "~"),
            Token::LeftShift => write!(f, "<<"),
            Token::RightShift => write!(f, ">>"),
            Token::LogicRightShift => write!(f, ">>>"),
            Token::Joker => write!(f, "_"),
        }
    }
}

/// Converts a formula source string into a token stream.
pub struct Tokenizer {
    /// The source split into characters, so positions are character offsets.
    chars: Vec<char>,
    /// Offset of the next character to read.
    position: usize,
    /// Tokens already produced but not yet returned. Dice notation needs it: `2d6` is
    /// returned as the five tokens of `dice(2, 6)`, one at a time.
    pending: VecDeque<Token>,
}

impl Tokenizer {
    /// Creates a tokenizer over `source` at character offset zero.
    pub fn new(source: &str) -> Self {
        Self {
            chars: source.chars().collect(),
            position: 0,
            pending: VecDeque::new(),
        }
    }

    /// Tokenizes the complete formula source.
    pub fn tokenize(mut self) -> Result<Vec<Token>> {
        let mut tokens = Vec::new();
        loop {
            let token = self.next_token()?;
            let is_end = token == Token::End;
            tokens.push(token);
            if is_end {
                break;
            }
        }
        Ok(tokens)
    }

    /// Scans and returns the next token from the formula source.
    fn next_token(&mut self) -> Result<Token> {
        if let Some(token) = self.pending.pop_front() {
            return Ok(token);
        }
        while self
            .chars
            .get(self.position)
            .is_some_and(|character| character.is_whitespace())
        {
            self.position += 1;
        }
        let Some(character) = self.chars.get(self.position).copied() else {
            return Ok(Token::End);
        };

        if character == '#' {
            let start = self.position;
            self.position += 1;
            return self.radix_integer(16, start);
        }
        if character.is_ascii_digit() {
            return self.number_or_dice();
        }
        if character == '\'' || character == '"' {
            return self.string(character);
        }
        if character == '$' {
            if self
                .chars
                .get(self.position + 1)
                .is_some_and(|character| is_word(*character))
            {
                self.position += 1;
                return self.identifier();
            }
            return Err(Error::Lexical { position: self.position, kind: LexError::UnexpectedCharacter('$') });
        }
        if character == '_' || character.is_alphabetic() {
            return self.identifier();
        }

        self.position += 1;
        Ok(match character {
            '+' => Token::Plus,
            '-' => {
                if self.chars.get(self.position) == Some(&'>') {
                    self.position += 1;
                    Token::Arrow
                } else {
                    Token::Minus
                }
            }
            '*' => {
                if self.chars.get(self.position) == Some(&'*') {
                    self.position += 1;
                    Token::StarStar
                } else {
                    Token::Star
                }
            },
            '%' => Token::Percent,
            '&' => {
                if self.chars.get(self.position) == Some(&'&') {
                    self.position += 1;
                    Token::AndAnd
                } else {
                    Token::Ampersand
                }
            }
            '^' => Token::Caret,
            '|' => {
                if self.chars.get(self.position) == Some(&'|') {
                    self.position += 1;
                    Token::OrOr
                } else {
                    Token::Pipe
                }
            }
            '(' => Token::LeftParen,
            ')' => Token::RightParen,
            '[' => Token::LeftBracket,
            ']' => Token::RightBracket,
            '{' => Token::LeftBrace,
            '}' => Token::RightBrace,
            ',' => Token::Comma,
            ':' => Token::Colon,
            '.' => Token::Dot,
            '~' => Token::Tilde,
            '?' => {
                if self.chars.get(self.position) == Some(&'?') {
                    self.position += 1;
                    Token::QuestionQuestion
                } else {
                    return Err(Error::Lexical { position: self.position - 1, kind: LexError::LoneQuestionMark });
                }
            }
            '/' => {
                if self.chars.get(self.position) == Some(&'/') {
                    self.position += 1;
                    Token::FloorSlash
                } else {
                    Token::Slash
                }
            }
            '=' => {
                if self.chars.get(self.position) == Some(&'=') {
                    self.position += 1;
                    if self.chars.get(self.position) == Some(&'=') {
                        self.position += 1;
                        Token::EqualEqualEqual
                    } else {
                        Token::EqualEqual
                    }
                } else {
                    Token::Equal
                }
            }
            '!' => {
                if self.chars.get(self.position) == Some(&'=') {
                    self.position += 1;
                    if self.chars.get(self.position) == Some(&'=') {
                        self.position += 1;
                        Token::BangEqualEqual
                    } else {
                        Token::BangEqual
                    }
                } else {
                    Token::Bang
                }
            }
            '<' => {
                let n = self.chars.get(self.position);
                if n == Some(&'=') {
                    self.position += 1;
                    Token::LessEqual
                } else if n == Some(&'<') {
                    self.position += 1;
                    Token::LeftShift
                } else {
                    Token::Less
                }
            }
            '>' => {
                let n = self.chars.get(self.position);
                if n == Some(&'=') {
                    self.position += 1;
                    Token::GreaterEqual
                } else if n == Some(&'>') {
                    self.position += 1;
                    let m = self.chars.get(self.position);
                    if m == Some(&'>') {
                        self.position += 1;
                        Token::LogicRightShift
                    } else {
                        Token::RightShift
                    }
                } else {
                    Token::Greater
                }
            }
            _ => return Err(Error::Lexical { position: self.position - 1, kind: LexError::UnexpectedCharacter(character) }),
        })
    }

    /// Reads digits after a radix prefix, applying identical validation to `#` and `0x`.
    fn radix_integer(&mut self, radix: u32, literal_start: usize) -> Result<Token> {
        let digits_start = self.position;
        while self
            .chars
            .get(self.position)
            .is_some_and(|character| character.to_digit(radix).is_some())
        {
            self.position += 1;
        }
        if self.position == digits_start {
            return Err(Error::Lexical { position: self.position, kind: LexError::MissingDigits { radix } });
        }
        if self
            .chars
            .get(self.position)
            .is_some_and(|character| character.is_ascii_alphanumeric() || *character == '_')
        {
            return Err(Error::Lexical { position: self.position, kind: LexError::InvalidDigit { radix } });
        }
        let digits: String = self.chars[digits_start..self.position].iter().collect();
        let value = i64::from_str_radix(&digits, radix).map_err(|source| {
            let literal: String = self.chars[literal_start..self.position].iter().collect();
            Error::Lexical { position: literal_start, kind: LexError::InvalidInteger { literal, source } }
        })?;
        Ok(Token::Int(value))
    }

    /// Tokenizes an integer, float, radix-prefixed integer, or dice notation.
    fn number_or_dice(&mut self) -> Result<Token> {
        let start = self.position;

        if self.chars.get(start) == Some(&'0') {
            if let Some(prefix) = self.chars.get(start + 1).copied() {
                let radix = match prefix {
                    'x' | 'X' => Some(16),
                    'b' | 'B' => Some(2),
                    'o' | 'O' => Some(8),
                    _ => None,
                };
                if let Some(radix) = radix {
                    self.position += 2;
                    return self.radix_integer(radix, start);
                }
            }
        }

        while self
            .chars
            .get(self.position)
            .is_some_and(|character| character.is_ascii_digit())
        {
            self.position += 1;
        }

        let integer_text: String = self.chars[start..self.position].iter().collect();
        if self.chars.get(self.position) == Some(&'d')
            && self
                .chars
                .get(self.position + 1)
                .is_some_and(|character| character.is_ascii_digit())
        {
            self.position += 1;
            let sides_start = self.position;
            while self
                .chars
                .get(self.position)
                .is_some_and(|character| character.is_ascii_digit())
            {
                self.position += 1;
            }
            let sides_text: String = self.chars[sides_start..self.position].iter().collect();
            let number = Self::parse_integer(&integer_text, start)?;
            let sides = Self::parse_integer(&sides_text, sides_start)?;
            self.pending.extend([
                Token::LeftParen,
                Token::Int(number),
                Token::Comma,
                Token::Int(sides),
                Token::RightParen,
            ]);
            return Ok(Token::Identifier("dice".to_owned()));
        }

        if self.chars.get(self.position) == Some(&'.')
            && self
                .chars
                .get(self.position + 1)
                .is_some_and(|character| character.is_ascii_digit())
        {
            self.position += 1;
            while self
                .chars
                .get(self.position)
                .is_some_and(|character| character.is_ascii_digit())
            {
                self.position += 1;
            }
            let text: String = self.chars[start..self.position].iter().collect();
            return text.parse::<f64>().map(Token::Float).map_err(|source| Error::Lexical {
                position: start, kind: LexError::InvalidFloat { literal: text, source },
            });
        }

        Ok(Token::Int(Self::parse_integer(&integer_text, start)?))
    }

    /// Parses decimal digits into an `i64`, reporting `position` (the literal's start) on failure,
    /// which happens when the literal does not fit in 64 bits.
    fn parse_integer(literal: &str, position: usize) -> Result<i64> {
        literal.parse().map_err(|source| Error::Lexical {
            position, kind: LexError::InvalidInteger { literal: literal.to_owned(), source },
        })
    }

    /// Tokenizes a quoted string literal.
    fn string(&mut self, quote: char) -> Result<Token> {
        let quote_start = self.position;
        if let Some(quote_end) = quoted_formula_literal_end(&self.chars, quote_start) {
            let output = self.chars[quote_start + 1..quote_end].iter().collect();
            self.position = quote_end + 1;
            return Ok(Token::String(output));
        }

        self.position += 1;
        let mut output = String::new();
        while let Some(character) = self.chars.get(self.position).copied() {
            self.position += 1;
            if character == quote {
                return Ok(Token::String(output));
            }
            if character == '\\' {
                let escaped = self
                    .chars
                    .get(self.position)
                    .copied()
                    .ok_or_else(|| Error::Lexical { position: self.position - 1, kind: LexError::IncompleteEscape })?;
                self.position += 1;
                output.push(match escaped {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    '\\' => '\\',
                    '\'' => '\'',
                    '"' => '"',
                    'u' => {
                        let hex_digits: String = self.chars[self.position..self.position + 4]
                            .iter()
                            .collect();
                        self.position += 4;
                        let code_point = u32::from_str_radix(&hex_digits, 16).map_err(|source| Error::Lexical {
                            position: self.position - 4,
                            kind: LexError::InvalidUnicodeEscape { literal: hex_digits.clone(), source: Some(source) },
                        })?;
                        char::from_u32(code_point).ok_or_else(|| Error::Lexical {
                            position: self.position - 4,
                            kind: LexError::InvalidUnicodeEscape { literal: hex_digits.clone(), source: None },
                        })?
                    },
                    other => other,
                });
            } else {
                output.push(character);
            }
        }
        Err(Error::Lexical { position: quote_start, kind: LexError::UnterminatedString })
    }

    /// Tokenizes an identifier or reserved keyword.
    fn identifier(&mut self) -> Result<Token> {
        let start = self.position;
        while self
            .chars
            .get(self.position)
            .is_some_and(|character| is_word(*character))
        {
            self.position += 1;
        }
        if start == self.position {
            return Err(Error::Lexical { position: start, kind: LexError::ExpectedIdentifier });
        }
        let id = self.chars[start..self.position].iter().collect();
        if id == "_" {
            return Ok(Token::Joker);
        }
        Ok(Token::Identifier(
            id,
        ))
    }
}

/// Builds a formula expression tree from a token stream.
pub struct Parser {
    /// Tokens read so far. With an attached tokenizer, more are pulled in on demand.
    tokens: Vec<Token>,
    /// Index of the next token to consume.
    position: usize,
    /// Source of further tokens when parsing incrementally (see [`parse_next`]); `None` when all
    /// tokens were supplied up front.
    tokenizer: Option<Tokenizer>,
    /// For incremental parsing: the source offset just after each token, so the caller learns
    /// where the parsed expression stopped.
    token_ends: Vec<usize>,
    /// A tokenizer error met while pulling tokens on demand, kept until the parser reaches it.
    lexical_error: Option<crate::err::Error>,
}

impl Parser {
    /// Creates a parser positioned before the first token.
    pub fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            position: 0,
            tokenizer: None,
            token_ends: Vec::new(),
            lexical_error: None,
        }
    }

    /// Parses the complete input into its typed representation.
    pub fn parse(mut self) -> Result<Expr> {
        let expression = self.parse_expression()?;
        if !matches!(self.peek(), Token::End) {
            return Err(Error::Syntax {
                token_index: self.position,
                kind: SyntaxError::TrailingToken { found: self.peek().clone() },
            });
        }
        Ok(expression)
    }

    /// Parses a complete expression according to formula precedence rules.
    fn parse_expression(&mut self) -> Result<Expr> {
        self.parse_conditional()
    }

    /// Parses `fn x, y -> expression` into an ordinary first-class function value.
    ///
    /// Empty parameter lists are written `fn -> expression`. Named parameters must be
    /// distinct identifiers and may not reuse formula-language reserved words.
    fn parse_function(&mut self) -> Result<Expr> {
        let mut parameters = Vec::new();
        let mut names = HashSet::new();
        if !matches!(self.peek(), Token::Arrow) {
            loop {
                parameters.push(self.parse_binding_pattern(&mut names, true, false)?);
                if !matches!(self.peek(), Token::Comma) {
                    break;
                }
                self.advance();
            }
        }
        self.expect(Token::Arrow)?;
        let body = self.parse_expression()?;
        Ok(Expr::Function(FormulaFunction::new(Some(parameters.into()), Arc::new(body))))
    }

    /// Parses `let x = value, y = value for expression`.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_let(&mut self) -> Result<Expr> {
        let mut bindings = Vec::new();
        let mut names = HashSet::new();
        loop {
            let pattern = self.parse_binding_pattern(&mut names, false, false)?;
            self.expect(Token::Equal)?;
            let value = self.parse_expression()?;
            bindings.push((pattern, value));
            if !matches!(self.peek(), Token::Comma) {
                break;
            }
            self.advance();
        }
        self.expect_identifier("for")?;
        let body = self.parse_expression()?;
        Ok(Expr::Let {
            bindings: bindings.into(),
            body: Arc::from(body),
        })
    }

    /// Parses nested list patterns, allowing rest captures only within a list context.
    fn parse_binding_pattern(
        &mut self,
        names: &mut HashSet<String>,
        parameter: bool,
        allow_rest: bool,
    ) -> Result<BindingPattern> {
        let token_index = self.position;
        match self.advance().clone() {
            Token::Joker => Ok(BindingPattern::Joker),
            Token::Identifier(name) => {
                if is_reserved_binding(&name) || (parameter && name == "args") {
                    return Err(Error::Syntax { token_index, kind: SyntaxError::InvalidBinding { name } });
                }
                if !names.insert(name.clone()) {
                    return Err(Error::Syntax { token_index, kind: SyntaxError::DuplicateBinding { name } });
                }
                Ok(BindingPattern::Name(name))
            }
            Token::Star if allow_rest => {
                let token_index = self.position;
                let found = self.advance().clone();
                if found == Token::Joker {
                    return Ok(BindingPattern::RestJoker);
                }
                let Token::Identifier(rest) = found else {
                    return Err(Error::Syntax {
                        token_index,
                        kind: SyntaxError::ExpectedBinding { found },
                    });
                };
                if is_reserved_binding(&rest) || (parameter && rest == "args") {
                    return Err(Error::Syntax { token_index, kind: SyntaxError::InvalidBinding { name: rest } });
                }
                if !names.insert(rest.clone()) {
                    return Err(Error::Syntax { token_index, kind: SyntaxError::DuplicateBinding { name: rest } });
                }
                Ok(BindingPattern::Rest { rest })
            }
            Token::LeftBracket => {
                let mut items = Vec::new();
                let mut has_rest = false;
                if !matches!(self.peek(), Token::RightBracket) {
                    loop {
                        let token_index = self.position;
                        let pattern = self.parse_binding_pattern(names, parameter, true)?;
                        if (matches!(pattern, BindingPattern::Rest { .. }) || matches!(pattern, BindingPattern::RestJoker))
                            && std::mem::replace(&mut has_rest, true)
                        {
                            return Err(Error::Syntax { token_index, kind: SyntaxError::MultipleRestPatterns });
                        }
                        items.push(pattern);
                        if !self.match_token(Token::Comma)
                            || matches!(self.peek(), Token::RightBracket)
                        {
                            break;
                        }
                    }
                }
                self.expect(Token::RightBracket)?;
                Ok(BindingPattern::List(items))
            }
            found => Err(Error::Syntax { token_index, kind: SyntaxError::ExpectedBinding { found } }),
        }
    }

    /// Parses conditional according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_conditional(&mut self) -> Result<Expr> {
        let then_expression = self.parse_coalesce()?;
        if self.match_identifier("if") {
            let condition = self.parse_coalesce()?;
            self.expect_identifier("else")?;
            let else_expression = self.parse_expression()?;
            Ok(Expr::Ternary {
                then_expression: Arc::from(then_expression),
                condition: Arc::from(condition),
                else_expression: Arc::from(else_expression),
            })
        } else {
            Ok(then_expression)
        }
    }

    /// Null fallback binds below OR and associates to the right.
    fn parse_coalesce(&mut self) -> Result<Expr> {
        let left = self.parse_or()?;
        if self.match_token(Token::QuestionQuestion) {
            Ok(Expr::Binary(
                Arc::new(left),
                BinaryOperator::Coalesce,
                Arc::new(self.parse_coalesce()?),
            ))
        } else {
            Ok(left)
        }
    }

    /// Parses or according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_or(&mut self) -> Result<Expr> {
        let mut expression = self.parse_xor()?;
        while self.match_identifier("or") || self.match_token(Token::OrOr) {
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::Or,
                Arc::from(self.parse_xor()?),
            );
        }
        Ok(expression)
    }

    /// Parses logical XOR between the OR and AND precedence levels.
    fn parse_xor(&mut self) -> Result<Expr> {
        let mut expression = self.parse_and()?;
        while self.match_identifier("xor") {
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::Xor,
                Arc::from(self.parse_and()?),
            );
        }
        Ok(expression)
    }

    /// Parses and according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_and(&mut self) -> Result<Expr> {
        let mut expression = self.parse_not()?;
        while self.match_identifier("and") || self.match_token(Token::AndAnd) {
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::And,
                Arc::from(self.parse_not()?),
            );
        }
        Ok(expression)
    }

    /// Parses not according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_not(&mut self) -> Result<Expr> {
        if self.match_identifier("not") {
            Ok(Expr::Unary(
                UnaryOperator::Not,
                Arc::from(self.parse_not()?),
            ))
        } else {
            self.parse_comparison()
        }
    }

    /// Parses comparison according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_comparison(&mut self) -> Result<Expr> {
        let first = self.parse_bit_or()?;
        let mut comparisons = Vec::new();
        loop {
            let is_not_in = matches!(self.peek(), Token::Identifier(value) if value == "not")
                && matches!(self.peek_n(1), Token::Identifier(next) if next == "in");
            let operator = match self.peek() {
                Token::EqualEqual => Some(BinaryOperator::Equal),
                Token::BangEqual => Some(BinaryOperator::NotEqual),
                Token::Less => Some(BinaryOperator::Less),
                Token::LessEqual => Some(BinaryOperator::LessEqual),
                Token::Greater => Some(BinaryOperator::Greater),
                Token::GreaterEqual => Some(BinaryOperator::GreaterEqual),
                Token::EqualEqualEqual => Some(BinaryOperator::StrictEqual),
                Token::BangEqualEqual => Some(BinaryOperator::StrictNotEqual),
                Token::Identifier(value) if value == "in" => Some(BinaryOperator::In),
                Token::Identifier(value) if value == "not" && is_not_in => {
                    self.advance();
                    Some(BinaryOperator::NotIn)
                }
                _ => None,
            };
            let Some(operator) = operator else {
                break;
            };
            self.advance();
            comparisons.push((operator, self.parse_bit_or()?));
        }
        if comparisons.is_empty() {
            Ok(first)
        } else {
            Ok(Expr::CompareChain(Arc::from(first), comparisons.into()))
        }
    }

    /// Parses bitwise OR according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_bit_or(&mut self) -> Result<Expr> {
        let mut expression = self.parse_bit_xor()?;
        while matches!(self.peek(), Token::Pipe) {
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::BitOr,
                Arc::from(self.parse_bit_xor()?),
            );
        }
        Ok(expression)
    }

    /// Parses bitwise XOR according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_bit_xor(&mut self) -> Result<Expr> {
        let mut expression = self.parse_bit_and()?;
        while matches!(self.peek(), Token::Caret) {
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::BitXor,
                Arc::from(self.parse_bit_and()?),
            );
        }
        Ok(expression)
    }

    /// Parses bitwise AND according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_bit_and(&mut self) -> Result<Expr> {
        let mut expression = self.parse_shift()?;
        while matches!(self.peek(), Token::Ampersand) {
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::BitAnd,
                Arc::from(self.parse_shift()?),
            );
        }
        Ok(expression)
    }

    /// Parses bitwise shifts according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_shift(&mut self) -> Result<Expr> {
        let mut expression = self.parse_sum()?;
        loop {
            let operator = match self.peek() {
                Token::LeftShift => Some(BinaryOperator::LeftShift),
                Token::RightShift => Some(BinaryOperator::RightShift),
                Token::LogicRightShift => Some(BinaryOperator::LogicRightShift),
                _ => None,
            };
            let Some(operator) = operator else {
                break;
            };
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                operator,
                Arc::from(self.parse_sum()?),
            );
        }
        Ok(expression)
    }

    /// Parses sum according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_sum(&mut self) -> Result<Expr> {
        let mut expression = self.parse_term()?;
        loop {
            let operator = match self.peek() {
                Token::Plus => Some(BinaryOperator::Add),
                Token::Minus => Some(BinaryOperator::Subtract),
                _ => None,
            };
            let Some(operator) = operator else {
                break;
            };
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                operator,
                Arc::from(self.parse_term()?),
            );
        }
        Ok(expression)
    }

    /// Parses term according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_term(&mut self) -> Result<Expr> {
        let mut expression = self.parse_unary()?;
        loop {
            let operator = match self.peek() {
                Token::Star => Some(BinaryOperator::Multiply),
                Token::Slash => Some(BinaryOperator::Divide),
                Token::FloorSlash => Some(BinaryOperator::FloorDivide),
                Token::Percent => Some(BinaryOperator::Modulo),
                _ => None,
            };
            let Some(operator) = operator else {
                break;
            };
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                operator,
                Arc::from(self.parse_unary()?),
            );
        }
        Ok(expression)
    }

    /// Parses unary according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Token::Bang => {
                self.advance();
                Ok(Expr::Unary(
                    UnaryOperator::Not,
                    Arc::from(self.parse_unary()?),
                ))
            }
            Token::Plus => {
                self.advance();
                Ok(Expr::Unary(
                    UnaryOperator::Positive,
                    Arc::from(self.parse_unary()?),
                ))
            }
            Token::Minus => {
                self.advance();
                Ok(Expr::Unary(
                    UnaryOperator::Negative,
                    Arc::from(self.parse_unary()?),
                ))
            }
            Token::Tilde => {
                self.advance();
                Ok(Expr::Unary(
                    UnaryOperator::BitwiseNot,
                    Arc::from(self.parse_unary()?),
                ))
            }
            _ => self.parse_power(),
        }
    }

    /// Parses power according to formula precedence rules.
    fn parse_power(&mut self) -> Result<Expr> {
        let mut expression = self.parse_postfix()?;
        if matches!(self.peek(), Token::StarStar) {
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::Power,
                Arc::from(self.parse_unary()?),
            );
        }
        Ok(expression)
    }

    /// Parses postfix according to formula precedence rules.
    ///
    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expression = self.parse_primary()?;
        loop {
            match self.peek() {
                Token::LeftParen => {
                    self.advance();
                    let mut arguments = Vec::new();
                    if !matches!(self.peek(), Token::RightParen) {
                        loop {
                            arguments.push(self.parse_expression()?);
                            if matches!(self.peek(), Token::Comma) {
                                self.advance();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(Token::RightParen)?;
                    expression = Expr::Call(Arc::from(expression), arguments.into());
                }
                Token::Dot => {
                    self.advance();
                    let token_index = self.position;
                    let property = match self.advance().clone() {
                        Token::Identifier(property) => Index::String(property.into()),
                        Token::Int(index) if index >= 0 => Index::Int(index),
                        found => return Err(Error::Syntax { token_index, kind: SyntaxError::ExpectedProperty { found } }),
                    };
                    expression = Expr::Get(Arc::from(expression), property);
                }
                Token::LeftBracket => {
                    self.advance();
                    let start = if matches!(self.peek(), Token::Colon) {
                        None
                    } else {
                        Some(Arc::new(self.parse_expression()?))
                    };
                    if self.match_token(Token::Colon) {
                        let end = if matches!(self.peek(), Token::Colon | Token::RightBracket) {
                            None
                        } else {
                            Some(Arc::new(self.parse_expression()?))
                        };
                        let step = if self.match_token(Token::Colon) && !matches!(self.peek(), Token::RightBracket) {
                            Some(Arc::new(self.parse_expression()?))
                        } else {
                            None
                        };
                        self.expect(Token::RightBracket)?;
                        expression = Expr::Slice { object: Arc::new(expression), start, end, step };
                    } else {
                        self.expect(Token::RightBracket)?;
                        expression = Expr::Index(Arc::new(expression), start.expect("an index was parsed"));
                    }
                }
                _ => break,
            }
        }
        Ok(expression)
    }

    /// Parses primary according to formula precedence rules.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_primary(&mut self) -> Result<Expr> {
        let token_index = self.position;
        match self.advance().clone() {
            Token::Joker => Ok(Expr::Joker),
            // Recognize expression keywords wherever an operand is accepted.
            // Their bodies still consume a full expression, preserving scope.
            Token::Identifier(value) if value == "let" => self.parse_let(),
            Token::Identifier(value) if value == "fn" => self.parse_function(),
            Token::Int(value) => Ok(Expr::Literal(EvalValue::Int(value))),
            Token::Float(value) => Ok(Expr::Literal(EvalValue::Float(value))),
            Token::String(value) => Ok(Expr::Literal(EvalValue::String(value.into()))),
            Token::Identifier(value) if value == "True" || value == "true" => {
                Ok(Expr::Literal(EvalValue::Bool(true)))
            }
            Token::Identifier(value) if value == "False" || value == "false" => {
                Ok(Expr::Literal(EvalValue::Bool(false)))
            }
            Token::Identifier(value) if value == "None" || value == "null" => {
                Ok(Expr::Literal(EvalValue::Null))
            }
            Token::Identifier(value) => Ok(match EvalType::from_name(&value) {
                Some(value_type) => Expr::Literal(EvalValue::Type(value_type)),
                None => Expr::Variable(Arc::from(value)),
            }),
            Token::LeftParen => {
                let expression = self.parse_expression()?;
                self.expect(Token::RightParen)?;
                Ok(expression)
            }
            Token::LeftBracket => {
                if matches!(self.peek(), Token::RightBracket) {
                    self.advance();
                    return Ok(Expr::Array(Arc::from(Vec::new())));
                }
                let first = self.parse_expression()?;
                if self.match_identifier("for") {
                    let (targets, iterable, filter) = self.parse_comprehension_clause()?;
                    self.expect(Token::RightBracket)?;
                    return Ok(Expr::ListComprehension {
                        value: Arc::from(first),
                        comprehension: Comprehension {
                            targets: targets.into(),
                            iterable: Arc::from(iterable),
                            filter: filter.map(Arc::from),
                        },
                    });
                }
                let mut values = vec![first];
                while matches!(self.peek(), Token::Comma) {
                    self.advance();
                    if matches!(self.peek(), Token::RightBracket) {
                        break;
                    }
                    values.push(self.parse_expression()?);
                }
                self.expect(Token::RightBracket)?;
                Ok(Expr::Array(Arc::from(values)))
            }
            Token::LeftBrace => {
                if matches!(self.peek(), Token::RightBrace) {
                    self.advance();
                    return Ok(Expr::Object(Vec::new().into()));
                }
                let first_key = self.parse_expression()?;
                self.expect(Token::Colon)?;
                let first_value = self.parse_expression()?;
                if self.match_identifier("for") {
                    let (targets, iterable, filter) = self.parse_comprehension_clause()?;
                    self.expect(Token::RightBrace)?;
                    return Ok(Expr::ObjectComprehension {
                        key: Arc::from(first_key),
                        value: Arc::from(first_value),
                        comprehension: Comprehension {
                            targets: targets.into(),
                            iterable: Arc::from(iterable),
                            filter: filter.map(Arc::from),
                        },
                    });
                }
                let mut entries = vec![(first_key, first_value)];
                while matches!(self.peek(), Token::Comma) {
                    self.advance();
                    if matches!(self.peek(), Token::RightBrace) {
                        break;
                    }
                    let key = self.parse_expression()?;
                    self.expect(Token::Colon)?;
                    let value = self.parse_expression()?;
                    entries.push((key, value));
                }
                self.expect(Token::RightBrace)?;
                Ok(Expr::Object(Arc::from(entries)))
            }
            found => Err(Error::Syntax { token_index, kind: SyntaxError::ExpectedExpression { found } }),
        }
    }

    /// Parses the variable binding, iterable, and optional filter of a comprehension.
    ///
    /// Required fields and variant-specific JSON types are checked immediately. Formula
    /// strings are preserved for runtime evaluation.
    fn parse_comprehension_clause(&mut self) -> Result<(Vec<BindingPattern>, Expr, Option<Expr>)> {
        let mut targets = Vec::new();
        let mut names = HashSet::new();
        let mut has_rest = false;
        let start = self.position;
        loop {
            let token_index = self.position;
            let target = self.parse_binding_pattern(&mut names, false, true)?;
            if matches!(target, BindingPattern::Rest { .. } | BindingPattern::RestJoker)
                && std::mem::replace(&mut has_rest, true)
            {
                return Err(Error::Syntax { token_index, kind: SyntaxError::MultipleRestPatterns });
            }
            targets.push(target);
            if !matches!(self.peek(), Token::Comma) {
                break;
            }
            self.advance();
        }
        if targets.len() == 1 && has_rest {
            return Err(Error::Syntax {
                token_index: start,
                kind: SyntaxError::ExpectedBinding { found: Token::Star },
            });
        }
        self.expect_identifier("in")?;
        let iterable = self.parse_coalesce()?;
        let filter = if self.match_identifier("if") {
            Some(self.parse_coalesce()?)
        } else {
            None
        };
        Ok((targets, iterable, filter))
    }

    /// Returns the current token without consuming it.
    fn peek(&mut self) -> &Token {
        self.peek_n(0)
    }

    /// Returns a later token without consuming the stream.
    fn peek_n(&mut self, offset: usize) -> &Token {
        self.fill_tokens(self.position + offset);
        self.tokens
            .get(self.position + offset)
            .unwrap_or(&Token::End)
    }

    /// Lazily supplies lookahead for source parsing, retaining each token's end.
    fn fill_tokens(&mut self, position: usize) {
        while self.tokens.len() <= position {
            let Some(tokenizer) = self.tokenizer.as_mut() else {
                break;
            };
            let token = match tokenizer.next_token() {
                Ok(token) => token,
                Err(error) => {
                    // A lexical error only matters if the grammar requires this
                    // token. At an expression boundary it belongs to the suffix.
                    self.lexical_error = Some(error);
                    Token::End
                }
            };
            let is_end = token == Token::End;
            self.token_ends.push(tokenizer.position);
            self.tokens.push(token);
            if is_end {
                self.tokenizer = None;
            }
        }
    }

    /// Consumes and returns the current token.
    fn advance(&mut self) -> &Token {
        let position = self.position;
        self.fill_tokens(position);
        if self.position < self.tokens.len() {
            self.position += 1;
        }
        self.tokens.get(position).unwrap_or(&Token::End)
    }

    /// Consumes an identifier when it matches the requested text.
    fn match_identifier(&mut self, expected: &str) -> bool {
        if matches!(self.peek(), Token::Identifier(value) if value == expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consumes a token when it matches the requested kind.
    fn match_token(&mut self, expected: Token) -> bool {
        if self.peek() == &expected {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consumes an identifier or returns a parser error.
    fn expect_identifier(&mut self, expected: &str) -> Result<()> {
        if self.match_identifier(expected) {
            Ok(())
        } else {
            Err(Error::Syntax {
                token_index: self.position,
                kind: SyntaxError::ExpectedKeyword { expected: expected.to_owned(), found: self.peek().clone() },
            })
        }
    }

    /// Consumes an expected token or returns a parser error.
    fn expect(&mut self, expected: Token) -> Result<()> {
        if self.peek() == &expected {
            self.advance();
            Ok(())
        } else {
            Err(Error::Syntax {
                token_index: self.position,
                kind: SyntaxError::ExpectedToken { expected, found: self.peek().clone() },
            })
        }
    }
}

/// Returns whether a formula word cannot be used as a local binding name.
fn is_reserved_binding(name: &str) -> bool {
    EvalType::from_name(name).is_some() || matches!(
        name,
        "let"
            | "for"
            | "in"
            | "if"
            | "else"
            | "and"
            | "or"
            | "xor"
            | "not"
            | "True"
            | "False"
            | "None"
            | "true"
            | "false"
            | "null"
            | "fn"
    )
}

/// Compiles a formula format string into an expression delimited with `${...}`. If the string is a full formula, return simply that expression.
/// If the string is text with spliced expressions, splits it into a list of strings and functions that produce the spliced values, and end with a call to `list.fmt` to format the final output.
pub fn compile_fmt(formula: &str) -> Result<Expr> {
    if let Some(expr) = fully_wrapped_formula(formula) {
        let tokens = Tokenizer::new(expr);
        let parser = Parser::new(tokens.tokenize()?);
        parser.parse()
    } else {
        let mut parts: Vec<EvalValue> = Vec::new();
        let mut pos = 0;
        let mut end = 0;
        let len = formula.chars().count();
        while pos + end < len {
            let c = formula.chars().nth(pos+end).unwrap();
            if c == '$' && formula.chars().nth(pos + end + 1) == Some('{') {
                if end > 0 {
                    let slice = formula.chars().skip(pos).take(end).collect::<String>();
                    parts.push(EvalValue::String(slice.into()));
                    pos += end;
                    end = 0;
                }
                // Skip the `${`
                pos += end + 2;
                // Find the closing `}`
                let mut brace_count = 1;
                let start = pos;
                while pos < len && brace_count > 0 {
                    let ch = formula.chars().nth(pos).unwrap();
                    if ch == '{' {
                        brace_count += 1;
                    } else if ch == '}' {
                        brace_count -= 1;
                    }
                    pos += 1;
                }
                // test if the formula inside `${...}` is incomplete
                if brace_count > 0 {
                    return Err(Error::UnclosedFormula)
                }
                // build the function from the parsed expression
                let expr = formula.chars().skip(start).take(pos - start - 1).collect::<String>();
                let tokens = Tokenizer::new(&expr);
                let parser = Parser::new(tokens.tokenize()?);
                let expr = parser.parse()?;
                let func = FormulaFunction::new(None, Arc::new(expr));
                let closure = FormulaClosure::without_captures(func);
                let func = EvalValue::Func(Arc::new(Function::User(closure)));
                parts.push(func);
            } else {
                end += 1;
            }
        }
        if end > 0 {
            let slice = formula.chars().skip(pos).take(end).collect::<String>();
            parts.push(EvalValue::String(slice.into()));
        }
        // assemble the final expression from the collected parts
        let list = EvalValue::Array(parts.into());
        Ok(Expr::Call(
            Arc::new(Expr::Get(
                Arc::new(Expr::Literal(list)),
                "fmt".into(),
            )),
            Arc::from([]),
        ))
    }
}

/// Compiles a formula string into an abstract syntax tree (`Expr`).
/// Returns an error if the formula contains syntax errors.
pub fn compile_expr(formula: &str) -> Result<Expr> {
    let tokens = Tokenizer::new(formula);
    let parser = Parser::new(tokens.tokenize()?);
    parser.parse()
}

#[allow(unused)]
pub mod builtins {
    use std::{cmp::Ordering, sync::Arc};

    use crate::formula::{
        Env, EvalKey, EvalType, EvalValue, FormulaEngine, Function, expect_arity, expect_arity_between, full_formula, get_path, has_path, indexof_object, indexof_str, minmax, mul_values, normalize_index, pop_values, power_values, python_round, range_values, shuffle, sum_values, try_i64_to_f64, zip_arrays,
    };
    use crate::err::{ArgumentCount, Error, Message, Result, ResultContext, bail, error};
    use indexmap::IndexMap;
    use rand::distr::weighted::Weight;
use rand::{Rng, RngExt};
    use std::sync::LazyLock as Lazy;

    /// Registers `func` as a global built-in called `name`.
    fn build_env(env: &mut Env, name: &str, func: fn(&[EvalValue], &mut FormulaEngine, &Env) -> Result<EvalValue>) {
        let (key, f) = EvalValue::func(name, func);
        env.insert(key, f);
    }
    /// Registers `func` as the method `name` of the type `typ`. The built-in's own name is
    /// `{typ}_{name}` (for example `list_sum`), which keeps it unique in [`ALL_BUILTINS`] and is
    /// the name used when the function is serialized.
    fn build_dict(dict: &mut IndexMap<Arc<str>, EvalValue>, typ: &str, name: &str, func: fn(&[EvalValue], &mut FormulaEngine, &Env) -> Result<EvalValue>) {
        let key: Arc<str> = Arc::from(format!("{typ}_{name}"));
        dict.insert(name.into(), EvalValue::Func(Function::Builtin(key, Arc::new(func)).into()));
    }
    /// Copies every built-in of a registry into `dict`, keyed by its unique built-in name.
    fn insert_registry(dict: &mut IndexMap<Arc<str>, EvalValue>, reg: &IndexMap<Arc<str>, EvalValue>) {
        for value in reg.values() {
            if let EvalValue::Func(function) = value {
                if let Function::Builtin(key, _) = function.as_ref() {
                    dict.insert(key.clone(), value.clone());
                }
            }
        }
    }

    // ---- Globals ----

    /// The functions and type names available to every formula: `dice`, `min`, `range`, `sum`,
    /// the math functions, `int`, `str`, and so on.
    ///
    /// [`FormulaEngine::new`] uses it as its globals; [`FormulaEngine::with_globals`] replaces
    /// it, so pass an environment whose parent is `GLOBAL_ENV` to keep the built-ins.
    pub static GLOBAL_ENV: Lazy<Env<'static>> = Lazy::new(|| {
        let mut env = Env::new();

        build_env(&mut env, "dice", dice);
        build_env(&mut env, "min", min);
        build_env(&mut env, "max", max);
        build_env(&mut env, "abs", number_abs);
        build_env(&mut env, "pow", number_pow);
        build_env(&mut env, "round", number_round);
        for value_type in [EvalType::Bool, EvalType::Int, EvalType::Float, EvalType::Str,
            EvalType::List, EvalType::Dict, EvalType::Func, EvalType::Type] {
            env.insert(value_type.name(), EvalValue::Type(value_type));
        }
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

    /// `dice(count, sides)`, also written `2d6` in formulas: the sum of `count` rolls of a die
    /// with `sides` faces.
    ///
    /// Up to [`DICE_EXACT_LIMIT`] dice, every die is rolled, one step each. Above it, the sum is
    /// sampled in constant time from a normal approximation (see `approximate_dice_sum`).
    /// Arguments are converted with [`EvalValue::to_i64`].
    ///
    /// # Errors
    ///
    /// Fails for a negative count, fewer than one side, or a sum too large for an integer.
    pub fn dice(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("dice", &arguments, 2)?;
        let number = arguments[0].to_i64()?;
        let sides = arguments[1].to_i64()?;
        if number < 0 || sides <= 0 {
            bail!(InvalidArgument, "dice requires a nonnegative dice count and a positive number of sides")
        }
        if number > DICE_EXACT_LIMIT {
            // Constant time, so a single step whatever the number of dice.
            formula.charge_steps(1)?;
            return Ok(EvalValue::Int(approximate_dice_sum(number, sides, formula)?));
        }
        // One step per die actually rolled.
        formula.charge_steps(number as u64)?;
        let mut total = 0_i64;
        for _ in 0..number {
            total = total
                .checked_add(formula.rng.random_range(1..=sides))
                .ok_or_else(|| error!(Overflow, "Numeric overflow while rolling dice"))?;
        }
        Ok(EvalValue::Int(total))
    }

    /// Above this many dice, [`dice`] samples the sum from a normal approximation
    /// instead of rolling every die.
    pub const DICE_EXACT_LIMIT: i64 = 100;

    /// Samples the sum of `number` dice with `sides` sides in constant time.
    ///
    /// By the central limit theorem the sum of many independent dice is close to a normal
    /// distribution with mean `n(s+1)/2` and variance `n(s²-1)/12`. A standard normal value
    /// drawn with the Box-Muller transform is scaled to that curve, rounded to the nearest
    /// integer and clamped to the possible range `[n, n*s]`. Beyond about 30 dice the
    /// difference from the exact distribution is negligible for game use.
    fn approximate_dice_sum(number: i64, sides: i64, formula: &mut FormulaEngine) -> Result<i64> {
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
            bail!(Overflow, "Numeric overflow while rolling dice");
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        minmax(&arguments, Ordering::Less)
    }
    /// `max(a, b, ...)`, or the method `x.max(y, ...)` on numbers: the largest argument by
    /// formula ordering. Arguments that cannot be compared with the current largest are
    /// skipped. For the largest element of a list, use `list.max()`.
    ///
    /// # Errors
    ///
    /// Fails with no arguments.
    pub fn max(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        minmax(&arguments, Ordering::Greater)
    }
    /*
    pub fn fn_str(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("str", &arguments, 1)?;
        Ok(EvalValue::String(arguments[0].to_string().into()))
    }
    pub fn int(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("int", &arguments, 1)?;
        Ok(EvalValue::Int(arguments[0].to_i64()?))
    }
    pub fn float(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("float", &arguments, 1)?;
        Ok(EvalValue::Float(arguments[0].to_f64()?))
    }
    pub fn fn_bool(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("bool", &arguments, 1)?;
        Ok(EvalValue::Bool(arguments[0].truthy()))
    }
    */
    /// `zip(list1, list2, ...)`: pairs up lists element by element, as a list of rows. Stops at
    /// the shortest list. `zip([1, 2], ['a', 'b']) == [[1, 'a'], [2, 'b']]`.
    ///
    /// # Errors
    ///
    /// Fails with no arguments or when an argument is not a list.
    pub fn zip(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        let mut args = Vec::new();
        for argument in arguments.iter() {
            match argument {
                EvalValue::Array(values) => args.push(values.clone()),
                _ => bail!(Type, "zip requires lists as arguments"),
            }
        }
        if args.is_empty() {
            bail!(Type, "zip requires at least one list");
        }
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `zip` when allocations are not allowed")));
        }
        Ok(zip_arrays(&args))
    }
    /// `len(value)`: the number of elements of a list, entries of a dictionary, or characters
    /// (not bytes) of a string.
    ///
    /// # Errors
    ///
    /// A type error for any other value.
    pub fn len(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("len", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => Ok(EvalValue::Int(values.len() as i64)),
            EvalValue::Object(entries) => Ok(EvalValue::Int(entries.len() as i64)),
            EvalValue::String(value) => Ok(EvalValue::Int(value.chars().count() as i64)),
            _ => bail!(Type, "len requires a list, dictionary, or string"),
        }
    }
    /*
    pub fn fn_type(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("type", &arguments, 1)?;
        Ok(EvalValue::Type(arguments[0].value_type()))
    }
    */
    /// Tests if there is a variable with the name given as the argument within the environment.
    pub fn exists(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("exists", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::String(name) => Ok(EvalValue::Bool(env.get(name).is_some())),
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("fromentries", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(entries) => {
                if !formula.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use `fromentries` when allocations are not allowed")));
                }
                let mut obj = IndexMap::new();
                for entry in entries.iter() {
                    match entry {
                        EvalValue::Array(pair) if pair.len() == 2 => {
                            let key = EvalKey(pair[0].clone());
                            obj.insert(key, pair[1].clone());
                        }
                        _ => bail!(Type, "fromentries requires a list of pairs"),
                    }
                }
                Ok(EvalValue::Object(Arc::from(obj)))
            }
            _ => bail!(Type, "fromentries requires a list"),
        }
    }
    /// `random()`: a uniformly distributed float between [0.0, 1.0), drawn
    /// from the engine's RNG.
    pub fn random(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("random", &arguments, 0)?;
        Ok(EvalValue::Float(formula.rng.random_range(0.0..1.0)))
    }
    /// `range(stop)`, `range(start, stop)`, `range(start, stop, step)`: the list of integers from
    /// `start` (default 0) up to but excluding `stop`, every `step` (default 1, may be negative).
    /// See `range_values` for the details and errors.
    pub fn range(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `range` when allocations are not allowed")));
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("eval", arguments.len(), 1, 2)?;
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `eval` when allocations are not allowed")));
        }
        let expr = &arguments[0];
        let expression = match expr {
            EvalValue::String(s) => s.clone(),
            _ => return Ok(expr.clone()),
        };
        let local_env = if arguments.len() == 2 {
            let mut map = IndexMap::new();
            let EvalValue::Object(obj) = &arguments[1] else {
                bail!(Type, "eval requires a dictionary as its second argument")
            };
            for (key, value) in obj.iter() {
                match &key.0 {
                    EvalValue::String(s) => {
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
            Ok(EvalValue::String(formula.format(expression, &local_env)?))
        }
    }
    /// `error(message)`: fails on purpose with [`Error::User`] carrying the message (rendered
    /// as formula source). Without a message, the text is `Error!`. Catch it with `try`.
    pub fn error(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        if let Some(msg) = arguments.get(0) {
            if !formula.allow_alloc {
                // Formatting the value allocates. A string the formula already holds is
                // shared instead.
                return Err(match msg {
                    EvalValue::String(text) => Error::User(Message::Shared(text.clone())),
                    _ => Error::User(Message::Static("error() was called with a value that cannot be shown without allocating")),
                });
            }
            formula.charge_text(msg)?;
            bail!(User, "{}", msg.display_raw());
        } else {
            bail!(User, "Error!")
        }
    }
    /// Finds a value in a list, substring in a string, or value in a dictionary.
    pub fn indexof(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("indexof", arguments, 2)?;
        match &arguments[0] {
            EvalValue::Array(_) => array_indexof(arguments, formula, env),
            EvalValue::String(haystack) => {
                let EvalValue::String(needle) = &arguments[1] else {
                    bail!(Type, "indexof requires a string to search for in a string")
                };
                Ok(indexof_str(haystack, needle))
            }
            EvalValue::Object(values) => Ok(indexof_object(values, &arguments[1])),
            value => bail!(Type,
                "indexof cannot search in {}: a list, string, or dictionary is required",
                value.diagnostic()
            ),
        }
    }

    /// Calls a function with every item from a list as one positional argument.
    pub fn apply(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("apply", arguments, 2)?;
        let EvalValue::Array(values) = &arguments[1] else {
            bail!(Type, "apply requires a list as its second argument")
        };
        arguments[0].clone().call(values, formula, env)
    }

    /// Returns a NaN (Not a Number) float value.
    pub fn nan(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("nan", arguments, 0)?;
        Ok(EvalValue::Float(f64::NAN))
    }
    /// Returns an infinite float value.
    pub fn inf(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("inf", arguments, 0)?;
        Ok(EvalValue::Float(f64::INFINITY))
    }
    /// Compares two numeric values and returns an integer indicating their order.
    /// Returns a negative integer if the first is less than the second,
    /// zero if they are equal, and a positive integer if the first is greater.
    /// Both arguments must be numeric (either integers or floats).
    /// Uses total ordering for floating-point comparisons.
    pub fn order(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("order", arguments, 2)?;
        let a = &arguments[0];
        let b = &arguments[1];
        Ok(EvalValue::Int(a.total_cmp(b) as i64))
    }
    /// Tries to call a function and optionally handles errors.
    /// The first argument must be a function.
    /// The second argument, if provided, must be a function that takes an error dictionary.
    /// Returns the result of the first function if it succeeds, otherwise calls the error handler or returns `null`.
    pub fn fn_try(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        if arguments.len() < 1 || arguments.len() > 2 {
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
                Ok(EvalValue::Null)
            }
        }
        
    }
    /// Look up a method on a value and returns it if found (null otherwise).
    /// Usefull in case a field in a dictionary shadows a registered method.
    pub fn method(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("method", arguments, 2)?;
        let obj = &arguments[0];
        let met = match &arguments[1] {
            EvalValue::String(s) => s.clone(),
            _ => bail!(Type, "method requires a string as its second argument"),
        };
        let reg = match obj.method_registry() {
            Some(reg) => reg,
            None => return Ok(EvalValue::Null),
        };
        match reg.get(&met) {
            Some(m) => Ok(m.clone()),
            None => Ok(EvalValue::Null),
        }
    }

    /// Generates a list by calling a function for each index from 0 to n-1.
    /// equiv to range(n).map(f), but avoid generating the whole range list in memory.
    pub fn genlist(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("genlist", arguments, 2)?;
        let n = match &arguments[0] {
            EvalValue::Int(n) => *n,
            _ => bail!(Type, "genlist requires an integer as its first argument"),
        };
        if n < 0 {
            return Err(Error::InvalidArgument("genlist requires a non-negative integer as its first argument".into()));
        }
        let n = usize::try_from(n).unwrap_or(usize::MAX);
        let f = &arguments[1];

        let mut list = formula.try_vec(n)?;
        for i in 0..n {
            list.push(f.clone().call(&[EvalValue::Int(i as i64)], formula, env)?);
        }
        Ok(EvalValue::Array(list.into()))
    }

    /// `sin(x)`, or `x.sin()`: the sine of `x` radians, as a float.
    pub fn sin(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("sin", arguments, 1)?;
        match &arguments[0] {
            EvalValue::Int(n) => Ok(EvalValue::Float((*n as f64).sin())),
            EvalValue::Float(n) => Ok(EvalValue::Float(n.sin())),
            _ => bail!(Type, "sin requires a number as its argument"),
        }
    }
    /// `cos(x)`, or `x.cos()`: the cosine of `x` radians, as a float.
    pub fn cos(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("cos", arguments, 1)?;
        match &arguments[0] {
            EvalValue::Int(n) => Ok(EvalValue::Float((*n as f64).cos())),
            EvalValue::Float(n) => Ok(EvalValue::Float(n.cos())),
            _ => bail!(Type, "cos requires a number as its argument"),
        }
    }
    /// `tan(x)`, or `x.tan()`: the tangent of `x` radians, as a float.
    ///
    /// # Errors
    ///
    /// Fails when the result is not finite (an infinite or NaN argument).
    pub fn tan(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("tan", arguments, 1)?;
        let res = match &arguments[0] {
            EvalValue::Int(n) =>(*n as f64).tan(),
            EvalValue::Float(n) => n.tan(),
            _ => bail!(Type, "tan requires a number as its argument"),
        };
        if !res.is_finite() {
            return Err(Error::InvalidArgument("tan argument resulted in non-finite value".into()));
        }
        Ok(EvalValue::Float(res))
    }
    /// `cot(x)`, or `x.cot()`: the cotangent of `x` radians, `cos(x) / sin(x)`.
    ///
    /// # Errors
    ///
    /// Fails when the result is not finite, for example at `x = 0`.
    pub fn cot(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("cot", arguments, 1)?;
        let res = match &arguments[0] {
            EvalValue::Int(n) => {
                let n = *n as f64;
                n.cos() / n.sin()
            },
            EvalValue::Float(n) => n.cos() / n.sin(),
            _ => bail!(Type, "cot requires a number as its argument"),
        };
        if !res.is_finite() {
            return Err(Error::InvalidArgument("cot argument resulted in non-finite value".into()));
        }
        Ok(EvalValue::Float(res))
    }
    /// `asin(x)`, or `x.asin()`: the arcsine of `x`, in radians between `-pi/2` and `pi/2`.
    ///
    /// # Errors
    ///
    /// Fails when `x` is outside `[-1, 1]`.
    pub fn asin(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("asin", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "asin requires a number as its argument"),
        };
        if x < -1.0 || x > 1.0 {
            return Err(Error::InvalidArgument("asin argument out of range".into()));
        }
        Ok(EvalValue::Float(x.asin()))
    }
    /// `acos(x)`, or `x.acos()`: the arccosine of `x`, in radians between `0` and `pi`.
    ///
    /// # Errors
    ///
    /// Fails when `x` is outside `[-1, 1]`.
    pub fn acos(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("acos", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "acos requires a number as its argument"),
        };
        if x < -1.0 || x > 1.0 {
            return Err(Error::InvalidArgument("acos argument out of range".into()));
        }
        Ok(EvalValue::Float(x.acos()))
    }
    /// `atan(x)`, or `x.atan()`: the arctangent of `x`, in radians between `-pi/2` and `pi/2`.
    pub fn atan(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("atan", arguments, 1)?;
        match &arguments[0] {
            EvalValue::Int(n) => Ok(EvalValue::Float((*n as f64).atan())),
            EvalValue::Float(n) => Ok(EvalValue::Float(n.atan())),
            _ => bail!(Type, "atan requires a number as its argument"),
        }
    }
    /// `atan2(y, x)`, or `y.atan2(x)`: the angle in radians of the point `(x, y)`, between
    /// `-pi` and `pi`. Note the argument order: `y` comes first.
    pub fn atan2(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("atan2", arguments, 2)?;
        let x = match &arguments[1] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "atan2 requires numbers as its arguments"),
        };
        let y = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "atan2 requires numbers as its arguments"),
        };
        Ok(EvalValue::Float(y.atan2(x)))
    }
    /// `sec(x)`, or `x.sec()`: the secant of `x` radians, `1 / cos(x)`.
    ///
    /// # Errors
    ///
    /// Fails for a non-finite argument.
    pub fn sec(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("sec", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "sec requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("sec argument must be a finite number".into()));
        }
        // error or nan when cos(x) is zero?
        Ok(EvalValue::Float(1.0 / x.cos()))
    }
    /// `csc(x)`, or `x.csc()`: the cosecant of `x` radians, `1 / sin(x)`. At `x = 0` the result
    /// is infinite rather than an error.
    ///
    /// # Errors
    ///
    /// Fails for a non-finite argument.
    pub fn csc(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("csc", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "csc requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("csc argument must be a finite number".into()));
        }
        // error or nan when sin(x) is zero?
        Ok(EvalValue::Float(1.0 / x.sin()))
    }
    /// `pi()`: the constant π. Also available as `float.pi()`.
    pub fn pi(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("pi", arguments, 0)?;
        Ok(EvalValue::Float(std::f64::consts::PI))
    }
    /// `e()`: Euler's number. Also available as `float.e()`.
    pub fn e(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("e", arguments, 0)?;
        Ok(EvalValue::Float(std::f64::consts::E))
    }
    /// `eps()`: the machine epsilon of floats, the gap between `1.0` and the next float. Also
    /// available as `float.eps()`.
    pub fn eps(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("eps", arguments, 0)?;
        Ok(EvalValue::Float(f64::EPSILON))
    }
    /// `radians(degrees)`, or `x.radians()`: converts an angle from degrees to radians.
    ///
    /// # Errors
    ///
    /// Fails for a non-finite argument.
    pub fn radians(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("radians", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "radians requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("radians argument must be a finite number".into()));
        }
        Ok(EvalValue::Float(x.to_radians()))
    }
    /// `degrees(radians)`, or `x.degrees()`: converts an angle from radians to degrees.
    ///
    /// # Errors
    ///
    /// Fails for a non-finite argument.
    pub fn degrees(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("degrees", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "degrees requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("degrees argument must be a finite number".into()));
        }
        Ok(EvalValue::Float(x.to_degrees()))
    }
    /// `hypot(x, y)`, or `x.hypot(y)`: `sqrt(x² + y²)`, computed without intermediate overflow.
    pub fn hypot(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("hypot", arguments, 2)?;
        let x = match &arguments[0] {
            EvalValue::Float(f) => *f,
            EvalValue::Int(i) => *i as f64,
            _ => bail!(Type, "hypot requires numbers as its arguments"),
        };
        let y = match &arguments[1] {
            EvalValue::Float(f) => *f,
            EvalValue::Int(i) => *i as f64,
            _ => bail!(Type, "hypot requires numbers as its arguments"),
        };
        Ok(EvalValue::Float(x.hypot(y)))
    }
    /// `log(x, base)`, or `x.log(base)`: the logarithm of `x` in the given base.
    ///
    /// # Errors
    ///
    /// Fails unless both arguments are finite and positive and the base is not 1.
    pub fn log(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("log", arguments, 2)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "log requires numbers as its arguments"),
        };
        let base = match &arguments[1] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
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
        Ok(EvalValue::Float(x.log(base)))
    }
    /// `ln(x)`, or `x.ln()`: the natural logarithm of `x`.
    ///
    /// # Errors
    ///
    /// Fails unless `x` is finite and positive.
    pub fn ln(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("ln", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "ln requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("ln argument must be a finite number".into()));
        }
        if x <= 0.0 {
            return Err(Error::InvalidArgument("ln argument must be positive".into()));
        }
        Ok(EvalValue::Float(x.ln()))
    }
    /// `log2(x)`, or `x.log2()`: the base-2 logarithm of `x`.
    ///
    /// # Errors
    ///
    /// Fails unless `x` is finite and positive.
    pub fn log2(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("log2", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "log2 requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("log2 argument must be a finite number".into()));
        }
        if x <= 0.0 {
            return Err(Error::InvalidArgument("log2 argument must be positive".into()));
        }
        Ok(EvalValue::Float(x.log2()))
    }
    /// `log10(x)`, or `x.log10()`: the base-10 logarithm of `x`.
    ///
    /// # Errors
    ///
    /// Fails unless `x` is finite and positive.
    pub fn log10(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("log10", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "log10 requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("log10 argument must be a finite number".into()));
        }
        if x <= 0.0 {
            return Err(Error::InvalidArgument("log10 argument must be positive".into()));
        }
        Ok(EvalValue::Float(x.log10()))
    }
    /// `exp(x)`, or `x.exp()`: e raised to the power `x`. Large arguments give `inf`.
    ///
    /// # Errors
    ///
    /// Fails for a non-finite argument.
    pub fn exp(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("exp", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "exp requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("exp argument must be a finite number".into()));
        }
        Ok(EvalValue::Float(x.exp()))
    }
    /// `expm1(x)`, or `x.expm1()`: `exp(x) - 1`, accurate even when `x` is close to zero.
    ///
    /// # Errors
    ///
    /// Fails for a non-finite argument.
    pub fn expm1(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("expm1", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "expm1 requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("expm1 argument must be a finite number".into()));
        }
        Ok(EvalValue::Float(x.exp_m1()))
    }
    /// `ln1p(x)`, or `x.ln1p()`: `ln(1 + x)`, accurate even when `x` is close to zero.
    ///
    /// # Errors
    ///
    /// Fails unless `x` is finite and greater than `-1`.
    pub fn ln1p(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("ln1p", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "ln1p requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("ln1p argument must be a finite number".into()));
        }
        if x <= -1.0 {
            return Err(Error::InvalidArgument("ln1p argument must be greater than -1".into()));
        }
        Ok(EvalValue::Float(x.ln_1p()))
    }
    /// `sqrt(x)`, or `x.sqrt()`: the square root of `x`, as a float.
    ///
    /// # Errors
    ///
    /// Fails unless `x` is finite and non-negative.
    pub fn sqrt(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("sqrt", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "sqrt requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("sqrt argument must be a finite number".into()));
        }
        if x < 0.0 {
            return Err(Error::InvalidArgument("sqrt argument must be non-negative".into()));
        }
        Ok(EvalValue::Float(x.sqrt()))
    }
    /// `cbrt(x)`, or `x.cbrt()`: the cube root of `x`, defined for negative numbers too.
    ///
    /// # Errors
    ///
    /// Fails for a non-finite argument.
    pub fn cbrt(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("cbrt", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "cbrt requires a number as its argument"),
        };
        if !x.is_finite() {
            return Err(Error::InvalidArgument("cbrt argument must be a finite number".into()));
        }
        Ok(EvalValue::Float(x.cbrt()))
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        if arguments.len() < 2 || arguments.len() > 4 {
            return Err(Error::Arity { function: "isclose".into(), expected: crate::err::ArgumentCount::Between { min: 2, max: 4 }, actual: arguments.len() });
        }
        let a = match &arguments[0] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "isclose requires numbers as its arguments"),
        };
        let b = match &arguments[1] {
            EvalValue::Int(n) => *n as f64,
            EvalValue::Float(n) => *n,
            _ => bail!(Type, "isclose requires numbers as its arguments"),
        };
        let rel_tol = if arguments.len() > 2 {
            match &arguments[2] {
                EvalValue::Int(n) => *n as f64,
                EvalValue::Float(n) => *n,
                EvalValue::Null => 1e-9,
                _ => bail!(Type, "isclose requires numbers as its arguments"),
            }
        } else {
            1e-9
        };
        let abs_tol = if arguments.len() > 3 {
            match &arguments[3] {
                EvalValue::Int(n) => *n as f64,
                EvalValue::Float(n) => *n,
                EvalValue::Null => 0.0,
                _ => bail!(Type, "isclose requires numbers as its arguments"),
            }
        } else {
            0.0
        };
        
        // Includes matching infinities and positive/negative zero.
        if a == b {
            return Ok(EvalValue::Bool(true));
        }

        // Unequal infinities cannot be close.
        if a.is_infinite() || b.is_infinite() {
            return Ok(EvalValue::Bool(false));
        }

        if a.is_nan() || b.is_nan() {
            return Ok(EvalValue::Bool(false));
        }

        if rel_tol.is_nan() {
            bail!(InvalidArgument, "isclose requires non-NaN relative tolerance");
        }
        if abs_tol.is_nan() {
            bail!(InvalidArgument, "isclose requires non-NaN absolute tolerance");
        }

        let diff = (a - b).abs();
        Ok(EvalValue::Bool(
            diff <= (rel_tol * a).abs()
                || diff <= (rel_tol * b).abs()
                || diff <= abs_tol
        ))
    }

    // ---- Array Methods ----
    /// Methods of lists, called as `list.name(...)`: `sum`, `sort`, `map`, `filter`, `join`, ...
    /// Each built-in receives the list as its first argument.
    pub static ARRAY_METHODS: Lazy<IndexMap<Arc<str>, EvalValue>> = Lazy::new(|| {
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("sum", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => sum_values(values),
            _ => bail!(Type, "sum requires a list"),
        }
    }
    /// `mul(list)`, or `list.mul()`: the product of the elements. The product of an empty list
    /// is `1`.
    pub fn array_mul(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("mul", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => mul_values(values),
            _ => bail!(Type, "mul requires a list"),
        }
    }
    /// `list.indexof(value)`: the position of the first element equal to `value` (by formula
    /// `==`), or `null` when there is none.
    pub fn array_indexof(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("indexof", &arguments, 2)?;
        match &arguments[0] {
            EvalValue::Array(values) => {
                let target = &arguments[1];
                for (i, value) in values.iter().enumerate() {
                    if value == target {
                        return Ok(EvalValue::Int(i as i64));
                    }
                }
                Ok(EvalValue::Null)
            }
            _ => bail!(Type, "indexof requires a list as its first argument"),
        }
    }
    /// `enum(list)`, or `list.enum()`: the list of `[index, element]` pairs, for
    /// `for i, x in list.enum()`.
    pub fn array_enum(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("enum", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => {
                if !formula.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use `enum` when allocations are not allowed")));
                }
                let mut enumerated = Vec::new();
                for (i, value) in values.iter().enumerate() {
                    enumerated.push(EvalValue::Array(Arc::from(vec![
                        EvalValue::Int(i as i64),
                        value.clone(),
                    ])));
                }
                Ok(EvalValue::Array(Arc::from(enumerated)))
            }
            _ => bail!(Type, "enum requires a list"),
        }
    }
    /// `flatten(list)`, or `list.flatten()`: flattens one level of nesting. Elements that are
    /// lists are spliced in; other elements are kept as they are.
    /// `flatten([1, [2, [3]]]) == [1, 2, [3]]`.
    pub fn array_flatten(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("flatten", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => {
                if !formula.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use `flatten` when allocations are not allowed")));
                }
                let size = values.iter().fold(0_usize, |size, value| match value {
                    EvalValue::Array(inner) => size.saturating_add(inner.len()),
                    _ => size.saturating_add(1),
                });
                let mut flattened = formula.try_vec(size)?;
                for value in values.iter() {
                    match value {
                        EvalValue::Array(inner) => {
                            flattened.extend(inner.iter().cloned());
                        }
                        _ => flattened.push(value.clone()),
                    }
                }
                Ok(EvalValue::Array(Arc::from(flattened)))
            }
            _ => bail!(Type, "flatten requires a list"),
        }
    }
    /// Flattens all nested lists in source order without recursive Rust calls.
    pub fn array_flat(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("flat", arguments, 1)?;
        let EvalValue::Array(values) = &arguments[0] else {
            bail!(Type, "flat requires a list");
        };
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `flat` when allocations are not allowed")));
        }
        let mut flattened = Vec::new();
        let mut stack = vec![values.iter()];
        // Shared sublists can make the flat result far larger than the input: charge
        // every visited element, so the walk stops once the budget runs out.
        while let Some(items) = stack.last_mut() {
            match items.next() {
                Some(EvalValue::Array(inner)) => {
                    formula.charge_items::<EvalValue>(1)?;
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
        Ok(EvalValue::Array(flattened.into()))
    }

    /// `list.len()`: the number of elements.
    pub fn array_len(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("len", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => Ok(EvalValue::Int(values.len() as i64)),
            _ => bail!(Type, "len requires a list"),
        }
    }
    /// `list.unique()`: the elements without duplicates, keeping the first occurrence of each.
    /// Duplicates are found with formula `==`, so `1`, `1.0` and `true` count as the same value.
    /// Takes time proportional to the square of the length.
    pub fn array_unique(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("unique", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => {
                if !formula.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use `unique` when allocations are not allowed")));
                }
                let mut seen = Vec::new();
                for value in values.iter() {
                    if !seen.contains(value) {
                        seen.push(value.clone());
                    }
                }
                Ok(EvalValue::Array(Arc::from(seen)))
            }
            _ => bail!(Type, "unique requires a list"),
        }
    }
    /// `list.sort()`: a sorted copy of the list, using the total order of
    /// [`EvalValue::total_cmp`], so lists mixing types can still be sorted. The sort is stable.
    pub fn array_sort(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("sort", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => {
                if !formula.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use `sort` when allocations are not allowed")));
                }
                let mut sorted = values.to_vec();
                sorted.sort_by(EvalValue::total_cmp);
                Ok(EvalValue::Array(Arc::from(sorted)))
            }
            _ => bail!(Type, "sort requires a list"),
        }
    }
    /// Evaluates each key exactly once, in input order, with the usual value/index callback.
    fn keyed_values(
        name: &str,
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<Vec<(EvalValue, EvalValue)>> {
        expect_arity(name, arguments, 2)?;
        let EvalValue::Array(values) = &arguments[0] else {
            bail!(Type, "{name} requires a list");
        };
        if !arguments[1].is_callable() {
            bail!(Type, "{name} requires a key function");
        }
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `keyed_values` when allocations are not allowed")));
        }
        values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let key = arguments[1]
                    .clone()
                    .call(&[value.clone(), EvalValue::Int(index as i64)], formula, env)
                    .with_context(|| format!("Key for {name} at element {index}"))?;
                Ok((key, value.clone()))
            })
            .collect()
    }

    /// A fallible stable merge sort propagates incomparable-key errors without panicking.
    fn sort_keyed(mut values: Vec<(EvalValue, EvalValue)>) -> Result<Vec<(EvalValue, EvalValue)>> {
        if values.len() < 2 {
            return Ok(values);
        }
        let right = values.split_off(values.len() / 2);
        let mut left = sort_keyed(values)?.into_iter().peekable();
        let mut right = sort_keyed(right)?.into_iter().peekable();
        let mut result = Vec::with_capacity(left.len() + right.len());
        while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
            if super::compare_values(&a.0, &b.0)? != Ordering::Greater {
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `sort_by` when allocations are not allowed")));
        }
        let values = keyed_values("sortby", arguments, formula, env)?;
        for (key, _) in &values {
            super::compare_values(key, key)?;
        }
        let sorted = sort_keyed(values).context("Comparing sortby keys")?;
        Ok(EvalValue::Array(
            sorted.into_iter().map(|(_, value)| value).collect(),
        ))
    }

    /// Returns the extreme element (min or max) of an array based on a key function.
    /// Uses total ordering for comparison of keys
    fn array_extreme_by_inner(
        name: &str,
        direction: Ordering,
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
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
        Ok(EvalValue::Array(Arc::from(vec![mn.1, mx.1])))
    }

    /// `list.minby(key)`: the element with the smallest `key(element)`.
    pub fn array_min_by(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        array_extreme_by_inner("minby", Ordering::Less, arguments, formula, env)
    }

    /// `list.maxby(key)`: the element with the largest `key(element)`.
    pub fn array_max_by(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        array_extreme_by_inner  ("maxby", Ordering::Greater, arguments, formula, env)
    }

    /// `list.groupby(key)`: a dictionary from each distinct `key(element)` to the list of
    /// elements with that key, in order of first appearance.
    pub fn array_group_by(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `groupby` when allocations are not allowed")));
        }
        let values = keyed_values("groupby", arguments, formula, env)?;
        let mut groups: IndexMap<EvalKey, Vec<EvalValue>> = IndexMap::new();
        for (key, value) in values {
            let key = EvalKey(key);
            groups.entry(key).or_default().push(value);
        }
        Ok(EvalValue::Object(Arc::new(
            groups
                .into_iter()
                .map(|(key, values)| (key, EvalValue::Array(values.into())))
                .collect(),
        )))
    }

    /// `list.reverse()`: a copy of the list in reverse order.
    pub fn array_reverse(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("reverse", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => {
                if !formula.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use `reverse` when allocations are not allowed")));
                }
                let mut reversed = values.to_vec();
                reversed.reverse();
                Ok(EvalValue::Array(Arc::from(reversed)))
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("take", &arguments, 2)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "take requires a list as its first argument"),
        };
        let count = match &arguments[1] {
            EvalValue::Int(i) => *i,
            _ => bail!(Type, "take requires an integer as its second argument"),
        };
        if count < 0 {
            bail!(InvalidArgument, "take requires a nonnegative integer as its second argument")
        }
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `take` when allocations are not allowed")));
        }
        Ok(EvalValue::Array(
            values.iter().take(count as usize).cloned().collect(),
        ))
    }
    /// `list.skip(n)`: the list without its first `n` elements (empty if it is shorter).
    ///
    /// # Errors
    ///
    /// Fails when `n` is negative or not an integer.
    pub fn array_skip(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("skip", &arguments, 2)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "skip requires a list as its first argument"),
        };
        let count = match &arguments[1] {
            EvalValue::Int(i) => *i,
            _ => bail!(Type, "skip requires an integer as its second argument"),
        };
        if count < 0 {
            bail!(InvalidArgument, "skip requires a nonnegative integer as its second argument")
        }
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `skip` when allocations are not allowed")));
        }
        Ok(EvalValue::Array(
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("slice", &arguments, 3)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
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
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `slice` when allocations are not allowed")));
        }
        Ok(EvalValue::Array(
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("chunks", &arguments, 2)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "chunks requires a list as its first argument"),
        };
        let size = match &arguments[1] {
            EvalValue::Int(i) => *i,
            _ => bail!(Type, "chunks requires an integer as its second argument"),
        };
        if size <= 0 {
            bail!(InvalidArgument, "chunks requires a positive integer as its second argument")
        }
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `chunks` when allocations are not allowed")));
        }
        Ok(EvalValue::Array(
            values
                .chunks(size as usize)
                .map(|chunk| EvalValue::Array(Arc::from(chunk.to_vec())))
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("windows", &arguments, 2)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "windows requires a list as its first argument"),
        };
        let size = match &arguments[1] {
            EvalValue::Int(i) => *i,
            _ => bail!(Type, "windows requires an integer as its second argument"),
        };
        if size <= 0 {
            bail!(InvalidArgument, "windows requires a positive integer as its second argument")
        }
        let size = usize::try_from(size).unwrap_or(usize::MAX);
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `windows` when allocations are not allowed")));
        }
        // Every window copies `size` values: the result grows with len × size.
        let count = (values.len() + 1).saturating_sub(size);
        formula.charge_items::<EvalValue>(count.saturating_mul(size.saturating_add(1)))?;
        Ok(EvalValue::Array(
            values
                .windows(size)
                .map(|window| EvalValue::Array(Arc::from(window.to_vec())))
                .collect(),
        ))
    }
    /// `list.all()` or `list.all(predicate)`: whether every element is truthy, or satisfies
    /// `predicate(element, index)`. Stops at the first failure; `true` for an empty list.
    pub fn array_all(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        array_quantify("all", true, arguments, formula, env)
    }
    /// `list.any()` or `list.any(predicate)`: whether some element is truthy, or satisfies
    /// `predicate(element, index)`. Stops at the first success; `false` for an empty list.
    pub fn array_any(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        array_quantify("any", false, arguments, formula, env)
    }

    /// Shared body of `all` (`all == true`) and `any` (`all == false`): scans until an element's
    /// truth differs from `all`, then returns the opposite of `all`.
    fn array_quantify(
        name: &str,
        all: bool,
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between(name, arguments.len(), 1, 2)?;
        let EvalValue::Array(values) = &arguments[0] else {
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
                    .call(&[value.clone(), EvalValue::Int(index as i64)], formula, env)
                    .with_context(|| format!("Predicate for {name} at element {index}"))?
                    .truthy()
            } else {
                value.truthy()
            };
            if truth != all {
                return Ok(EvalValue::Bool(!all));
            }
        }
        Ok(EvalValue::Bool(all))
    }
    /// `list.join(separator)`: one string made of the elements separated by `separator`.
    ///
    /// Each element is written as formula source ([`EvalValue::repr`]), so string elements keep
    /// their quotes: `['a', 'b'].join(', ')` gives the text `"a", "b"`. The size of the result is checked
    /// against the memory limit before it is built.
    pub fn array_join(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("join", &arguments, 2)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "join requires a list as its first argument"),
        };
        let separator = match &arguments[1] {
            EvalValue::String(s) => s,
            _ => bail!(Type, "join requires a string as its second argument"),
        };
        let mut size = separator.len().saturating_mul(values.len().saturating_sub(1));
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `join` when allocations are not allowed")));
        }
        for value in values.iter() {
            size = size.saturating_add(formula.charge_text(value)?);
        }
        formula.charge_alloc(separator.len().saturating_mul(values.len().saturating_sub(1)))?;
        let mut joined = String::new();
        joined.try_reserve(size).map_err(|_| Error::AllocationFailed { requested: size })?;
        for (index, value) in values.iter().enumerate() {
            if index > 0 {
                joined.push_str(separator);
            }
            joined.push_str(&value.display_raw());
        }
        Ok(EvalValue::String(joined.into()))
    }
    /// `list.choice()`: one element picked uniformly at random.
    ///
    /// # Errors
    ///
    /// Fails on an empty list.
    pub fn array_choice(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("choice", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => {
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("weighted", &arguments, 1)?;
        match &arguments[0] {
            EvalValue::Array(values) => {
                if values.is_empty() {
                    bail!(InvalidArgument, "weighted requires a nonempty list")
                }
                let mut total_weight = 0.0;
                let mut weighted_values = Vec::new();
                for value in values.iter() {
                    match value {
                        EvalValue::Array(pair) if pair.len() == 2 => {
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("shuffle", &arguments, 1)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "shuffle requires a list as its first argument"),
        };
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `shuffle` when allocations are not allowed")));
        }
        let mut shuffled = values.clone();
        shuffle(Arc::make_mut(&mut shuffled), &mut formula.rng);
        Ok(EvalValue::Array(shuffled))
    }
    /// `list.coalesce()`: the first element that is not `null`, or `null` if there is none.
    pub fn array_coalesce(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("coalesce", &arguments, 1)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "coalesce requires a list as its first argument"),
        };
        for value in values.iter() {
            if value != &EvalValue::Null {
                return Ok(value.clone());
            }
        }
        Ok(EvalValue::Null)
    }
    /// `list.tryget(index)` or `list.tryget(index, default)`: the element at `index` (negative
    /// counts from the end), or `default` (`null` if omitted) when the index is out of range,
    /// instead of failing like `list[index]`.
    pub fn array_tryget(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("tryget", arguments.len(), 2, 3)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "tryget requires a list as its first argument"),
        };
        let arguments = &arguments[1..];
        let mut index = match &arguments[0] {
            EvalValue::Int(i) => *i,
            _ => bail!(Type, "tryget requires an integer as its second argument"),
        };
        if index < 0 {
            index = values.len() as i64 + index;
        }
        if index < 0 || index >= values.len() as i64 {
            let default = arguments.get(1).cloned().unwrap_or(EvalValue::Null);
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
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("pop", arguments.len(), 1, 2)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "pop requires a list as its first argument"),
        };
        let arguments = &arguments[1..];
        let index = arguments
            .get(0)
            .map(|v| match v {
                EvalValue::Int(i) => Ok(*i),
                _ => bail!(Type, "pop requires an integer as its second argument"),
            })
            .transpose()?
            .map(|index| normalize_index(index, values.len()))
            .transpose()?;
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `pop` when allocations are not allowed")));
        }
        pop_values(&values.iter().collect::<Vec<_>>(), index)
    }

    /// Removes the first instance of a value from the list and return the [remainder, removed] (or [remainder] if not found).
    pub fn array_remove(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("remove", arguments, 2)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "remove requires a list as its first argument"),
        };
        let target = &arguments[1];
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `remove` when allocations are not allowed")));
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
            Ok(EvalValue::Array(vec![EvalValue::Array(result.into()), target.clone()].into()))
        } else {
            Ok(EvalValue::Array(vec![EvalValue::Array(result.into())].into()))
        }
    }

    /// Applies a callback to every list item. The callback receives value and index.
    pub fn array_map(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("map", arguments, 2)?;
        let EvalValue::Array(values) = &arguments[0] else {
            bail!(Type, "map requires a list as its first argument")
        };
        let function = arguments[1].clone();
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `map` when allocations are not allowed")));
        }
        let mut mapped = Vec::with_capacity(values.len());
        for (index, value) in values.iter().enumerate() {
            mapped.push(function.clone().call(
                &[value.clone(), EvalValue::Int(index as i64)],
                formula,
                env,
            )?);
        }
        Ok(EvalValue::Array(mapped.into()))
    }

    /// Keeps list items for which the callback returns a true value.
    pub fn array_filter(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("filter", arguments, 2)?;
        let EvalValue::Array(values) = &arguments[0] else {
            bail!(Type, "filter requires a list as its first argument")
        };
        let function = arguments[1].clone();
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `filter` when allocations are not allowed")));
        }
        let mut filtered = Vec::new();
        for (index, value) in values.iter().enumerate() {
            if function
                .clone()
                .call(&[value.clone(), EvalValue::Int(index as i64)], formula, env)?
                .truthy()
            {
                filtered.push(value.clone());
            }
        }
        Ok(EvalValue::Array(filtered.into()))
    }

    /// Removes the last `count` values from a list.
    pub fn array_drop(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("drop", &arguments, 2)?;
        let values = match &arguments[0] {
            EvalValue::Array(values) => values,
            _ => bail!(Type, "drop requires a list as its first argument"),
        };
        let count = match &arguments[1] {
            EvalValue::Int(i) => *i,
            _ => bail!(Type, "drop requires an integer as its second argument"),
        };
        if count < 0 {
            bail!(InvalidArgument, "drop requires a nonnegative integer as its second argument")
        }
        let rev_count = values.len() as i64 - count;
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `drop` when allocations are not allowed")));
        }
        if rev_count < 0 {
            return Ok(EvalValue::Array(Vec::new().into()));
        }
        Ok(EvalValue::Array(
            values.iter().take(rev_count as usize).cloned().collect(),
        ))
    }

    /// Returns every intermediate accumulator produced by a callback.
    ///
    /// The callback receives accumulator, current value, and index. Without an explicit
    /// initial value the first list item is both the initial accumulator and the first output.
    pub fn array_cumul(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("cumul", arguments.len(), 2, 3)?;
        let EvalValue::Array(values) = &arguments[0] else {
            bail!(Type, "cumul requires a list as its first argument")
        };
        let function = arguments[1].clone();
        let (mut accumulator, start, mut output) = match arguments.get(2) {
            Some(initial) => (initial.clone(), 0, Vec::with_capacity(values.len())),
            None => {
                let Some(first) = values.first() else {
                    return Ok(EvalValue::Array(Vec::new().into()));
                };
                (first.clone(), 1, vec![first.clone()])
            }
        };
        for (index, value) in values.iter().enumerate().skip(start) {
            accumulator = function.clone().call(
                &[accumulator, value.clone(), EvalValue::Int(index as i64)],
                formula,
                env,
            )?;
            output.push(accumulator.clone());
        }
        Ok(EvalValue::Array(output.into()))
    }

    /// Folds a list into one value with an optional initial accumulator.
    pub fn array_reduce(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("reduce", arguments.len(), 2, 3)?;
        let EvalValue::Array(values) = &arguments[0] else {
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
                &[accumulator, value.clone(), EvalValue::Int(index as i64)],
                formula,
                env,
            )?;
        }
        Ok(accumulator)
    }

    /// Calls a function with the list's values as positional arguments.
    pub fn array_apply(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("apply", arguments, 2)?;
        let EvalValue::Array(values) = &arguments[0] else {
            bail!(Type, "apply requires a list as its receiver")
        };
        arguments[1].clone().call(values, formula, env)
    }

    /// Returns the first list item accepted by a callback, or an optional default.
    pub fn array_find(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("find", arguments.len(), 2, 3)?;
        let EvalValue::Array(values) = &arguments[0] else {
            bail!(Type, "find requires a list as its first argument")
        };
        let function = arguments[1].clone();
        for (index, value) in values.iter().enumerate() {
            if function
                .clone()
                .call(&[value.clone(), EvalValue::Int(index as i64)], formula, env)?
                .truthy()
            {
                return Ok(value.clone());
            }
        }
        Ok(arguments.get(2).cloned().unwrap_or(EvalValue::Null))
    }
    /// Iter through a list of values, transforming each values into a str. If a value is a func, it is evaluated with no arguments.
    /// The second argument can be a dict (with string keys) providing additional environment variables for formatting.
    pub fn array_fmt(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("fmt", arguments.len(), 1, 2)?;
        let EvalValue::Array(values) = &arguments[0] else {
            bail!(Type, "fmt requires a list as its first argument")
        };
        let env_dict = match arguments.get(1) {
            Some(EvalValue::Object(d)) => {
                let mut dict = IndexMap::new();
                for (k, v) in d.iter() {
                    match &k.0 {
                        EvalValue::String(key) => {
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
                EvalValue::Func(_) => {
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
        Ok(EvalValue::String(final_string.into()))
    }

    /// `list.max()`: the largest element by formula ordering. Incomparable elements are treated
    /// as equal, so the result is unspecified for lists mixing types or containing NaN.
    ///
    /// # Errors
    ///
    /// Fails on an empty list.
    pub fn array_max(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("max", arguments, 1)?;
        let EvalValue::Array(values) = &arguments[0] else {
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
    /// `list.min()`: the smallest element by formula ordering. Incomparable elements are treated
    /// as equal, so the result is unspecified for lists mixing types or containing NaN.
    ///
    /// # Errors
    ///
    /// Fails on an empty list.
    pub fn array_min(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("min", arguments, 1)?;
        let EvalValue::Array(values) = &arguments[0] else {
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
    pub static OBJECT_METHODS: Lazy<IndexMap<Arc<str>, EvalValue>> = Lazy::new(|| {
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
        arguments: &'a [EvalValue],
    ) -> Result<&'a Arc<IndexMap<EvalKey, EvalValue>>> {
        match arguments.first() {
            Some(EvalValue::Object(values)) => Ok(values),
            _ => bail!(Type, "{name} requires a dictionary as its first argument"),
        }
    }

    /// `dict.len()`: the number of entries.
    pub fn object_len(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("len", arguments, 1)?;
        Ok(EvalValue::Int(
            object_argument("len", arguments)?.len() as i64
        ))
    }

    /// `dict.indexof(value)`: the key of the first entry whose value equals `value`, or `null`.
    pub fn object_indexof(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("indexof", arguments, 2)?;
        Ok(indexof_object(
            object_argument("indexof", arguments)?,
            &arguments[1],
        ))
    }

    /// `dict.keys()`: the keys, in insertion order.
    pub fn object_keys(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("keys", arguments, 1)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `keys` when allocations are not allowed")));
        }
        Ok(EvalValue::Array(
            object_argument("keys", arguments)?
                .keys()
                .cloned()
                .map(|k| k.0)
                .collect(),
        ))
    }

    /// `dict.values()`: the values, in insertion order.
    pub fn object_values(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("values", arguments, 1)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `values` when allocations are not allowed")));
        }
        Ok(EvalValue::Array(
            object_argument("values", arguments)?
                .values()
                .cloned()
                .collect(),
        ))
    }

    /// `dict.entries()`: the `[key, value]` pairs, in insertion order. The inverse of
    /// `fromentries`.
    pub fn object_entries(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("entries", arguments, 1)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `entries` when allocations are not allowed")));
        }
        Ok(EvalValue::Array(
            object_argument("entries", arguments)?
                .iter()
                .map(|(key, value)| {
                    EvalValue::Array(vec![key.0.clone(), value.clone()].into())
                })
                .collect(),
        ))
    }

    /// Splits a dotted path such as `"stats.hp"` into its segments.
    ///
    /// # Errors
    ///
    /// A type error when the path is not a string.
    fn object_path<'a>(name: &str, value: &'a EvalValue) -> Result<Vec<&'a str>> {
        let EvalValue::String(path) = value else {
            bail!(Type, "{name} requires a string path")
        };
        Ok(path.split('.').collect())
    }

    /// `dict.haspath("a.b.0")`: whether the dotted path leads to a value. Numeric segments index
    /// lists; other segments are string keys. Never fails on a missing segment.
    pub fn object_haspath(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("haspath", arguments, 2)?;
        object_argument("haspath", arguments)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `haspath` when allocations are not allowed")));
        }
        Ok(EvalValue::Bool(has_path(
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
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("getpath", arguments.len(), 2, 3)?;
        object_argument("getpath", arguments)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `getpath` when allocations are not allowed")));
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
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("tryget", arguments.len(), 2, 3)?;
        let values = object_argument("tryget", arguments)?;
        let key = EvalKey(arguments[1].clone());
        Ok(values
            .get(&key)
            .cloned()
            .unwrap_or_else(|| arguments.get(2).cloned().unwrap_or(EvalValue::Null)))
    }

    /// `dict.remove(key)`: a copy of the dictionary without `key` (unchanged if it was absent).
    /// The remaining entries keep their order.
    pub fn object_remove(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("remove", arguments, 2)?;
        let values = object_argument("remove", arguments)?;
        let key = EvalKey(arguments[1].clone());
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `remove` when allocations are not allowed")));
        }
        let mut result = values.clone();
        Arc::make_mut(&mut result).shift_remove(&key);
        Ok(EvalValue::Object(result))
    }

    /// Maps dictionary values while preserving their keys. The callback receives value and key.
    pub fn object_map(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("map", arguments, 2)?;
        let values = object_argument("map", arguments)?;
        let function = arguments[1].clone();
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `map` when allocations are not allowed")));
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
        Ok(EvalValue::Object(result.into()))
    }

    /// Keeps dictionary entries accepted by a callback receiving value and key.
    pub fn object_filter(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("filter", arguments, 2)?;
        let values = object_argument("filter", arguments)?;
        let function = arguments[1].clone();
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `filter` when allocations are not allowed")));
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
                .truthy()
            {
                result.insert(key.clone(), value.clone());
            }
        }
        Ok(EvalValue::Object(result.into()))
    }

    // ---- String Methods ----
    /// Methods of strings, called as `str.name(...)`: `upper`, `split`, `replace`, `fmt`, ...
    pub static STRING_METHODS: Lazy<IndexMap<Arc<str>, EvalValue>> = Lazy::new(|| {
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
        map
    });

    /// Returns the method's receiver as a string.
    ///
    /// # Errors
    ///
    /// A type error naming the method `name` when the receiver is not a string.
    fn string_argument<'a>(name: &str, arguments: &'a [EvalValue]) -> Result<&'a Arc<str>> {
        match arguments.first() {
            Some(EvalValue::String(value)) => Ok(value),
            _ => bail!(Type, "{name} requires a string as its first argument"),
        }
    }

    /// `str.len()`: the number of characters (Unicode scalar values, not bytes).
    pub fn string_len(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("len", arguments, 1)?;
        Ok(EvalValue::Int(
            string_argument("len", arguments)?.chars().count() as i64,
        ))
    }

    /// `str.indexof(substring)`: the character position of the first occurrence, or `null`.
    pub fn string_indexof(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("indexof", arguments, 2)?;
        let value = string_argument("indexof", arguments)?;
        let EvalValue::String(needle) = &arguments[1] else {
            bail!(Type, "indexof requires a string argument")
        };
        Ok(indexof_str(value, needle))
    }

    /// `str.lower()`: the string in lower case, following Unicode rules.
    pub fn string_lower(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("lower", arguments, 1)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `lower` when allocations are not allowed")));
        }
        Ok(EvalValue::String(
            string_argument("lower", arguments)?.to_lowercase().into(),
        ))
    }

    /// `str.upper()`: the string in upper case, following Unicode rules (`'ß'.upper() == 'SS'`).
    pub fn string_upper(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("upper", arguments, 1)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `upper` when allocations are not allowed")));
        }
        Ok(EvalValue::String(
            string_argument("upper", arguments)?.to_uppercase().into(),
        ))
    }

    /// `str.trim()`: the string without leading and trailing whitespace.
    pub fn string_trim(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("trim", arguments, 1)?;
        let value = string_argument("trim", arguments)?;
        let trimmed = value.trim();
        if trimmed == value.as_ref() {
            // Nothing to trim: the string is shared, not copied.
            return Ok(EvalValue::String(value.clone()));
        }
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `trim` when allocations are not allowed")));
        }
        Ok(EvalValue::String(trimmed.into()))
    }

    /// `str.replace(from, to)`: every occurrence of `from` replaced by `to`. An empty `from`
    /// matches between every character and at both ends. When the result can grow, its size is
    /// checked against the memory limit first.
    pub fn string_replace(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("replace", arguments, 3)?;
        let value = string_argument("replace", arguments)?;
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `replace` when allocations are not allowed")));
        }
        let (EvalValue::String(from), EvalValue::String(to)) = (&arguments[1], &arguments[2])
        else {
            bail!(Type, "replace requires two string arguments")
        };
        if to.len() > from.len() {
            // An empty pattern matches between every character, and once more at the end.
            let matches = if from.is_empty() {
                value.chars().count() + 1
            } else {
                value.matches(from.as_ref()).count()
            };
            formula.charge_alloc(
                value.len().saturating_add(matches.saturating_mul(to.len() - from.len())),
            )?;
        }
        Ok(EvalValue::String(
            value.replace(from.as_ref(), to.as_ref()).into(),
        ))
    }

    /// `str.split(separator)`: the pieces between occurrences of `separator`, including empty
    /// pieces. `'a,,b'.split(',') == ['a', '', 'b']`.
    pub fn string_split(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("split", arguments, 2)?;
        let value = string_argument("split", arguments)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `split` when allocations are not allowed")));
        }
        let EvalValue::String(separator) = &arguments[1] else {
            bail!(Type, "split requires a string separator")
        };
        Ok(EvalValue::Array(
            value
                .split(separator.as_ref())
                .map(|part| EvalValue::String(part.into()))
                .collect(),
        ))
    }

    /// `str.startswith(prefix)`: whether the string starts with `prefix`.
    pub fn string_startswith(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("startswith", arguments, 2)?;
        let value = string_argument("startswith", arguments)?;
        let EvalValue::String(prefix) = &arguments[1] else {
            bail!(Type, "startswith requires a string prefix")
        };
        Ok(EvalValue::Bool(value.starts_with(prefix.as_ref())))
    }

    /// `str.endswith(suffix)`: whether the string ends with `suffix`.
    pub fn string_endswith(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("endswith", arguments, 2)?;
        let value = string_argument("endswith", arguments)?;
        let EvalValue::String(suffix) = &arguments[1] else {
            bail!(Type, "endswith requires a string suffix")
        };
        Ok(EvalValue::Bool(value.ends_with(suffix.as_ref())))
    }

    /// `str.capitalize()`: the string with its first character in upper case. The rest is left
    /// unchanged (unlike Python, it is not lowered).
    pub fn string_capitalize(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("capitalize", arguments, 1)?;
        let value = string_argument("capitalize", arguments)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `capitalize` when allocations are not allowed")));
        }
        let mut characters = value.chars();
        let result = characters.next().map_or_else(String::new, |first| {
            first.to_uppercase().collect::<String>() + characters.as_str()
        });
        Ok(EvalValue::String(result.into()))
    }

    /// `str.title()`: every whitespace-separated word with its first character in upper case.
    /// Runs of whitespace are collapsed into single spaces.
    pub fn string_title(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("title", arguments, 1)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `title` when allocations are not allowed")));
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
        Ok(EvalValue::String(result.into()))
    }

    /// `str.slug()`: an identifier-friendly version of the string: lower case, with every
    /// character other than an ASCII letter or digit replaced by `_`
    /// (`'Fire Bolt!'.slug() == 'fire_bolt_'`). Accented letters become `_` as well.
    pub fn string_slug(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("slug", arguments, 1)?;
        if !_formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `slug` when allocations are not allowed")));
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
        Ok(EvalValue::String(result.into()))
    }

    /// `str.zfill(width)` or `str.zfill(width, fill)`: pads the string on the left with `fill`
    /// (default `'0'`) to at least `width` characters. Longer strings are unchanged.
    ///
    /// # Errors
    ///
    /// Fails for a negative width or a fill that is not exactly one character.
    pub fn string_zfill(
        arguments: &[EvalValue],
        formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("zfill", arguments.len(), 2, 3)?;
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `zfill` when allocations are not allowed")));
        }
        let value = string_argument("zfill", arguments)?;
        let width = arguments[1].to_i64()?;
        if width < 0 {
            bail!(InvalidArgument, "zfill requires a nonnegative width")
        }
        let fill = match arguments.get(2) {
            Some(EvalValue::String(fill)) if fill.chars().count() == 1 => {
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
        Ok(EvalValue::String(result.into()))
    }

    /// `text.fmt()` or `text.fmt(variables)`: expands `${...}` and `$name` substitutions in the
    /// text, like [`FormulaEngine::format`]. The optional dictionary adds variables that shadow
    /// the caller's. Substituted values are written in their `Display` form, so string values
    /// appear in double quotes.
    ///
    /// # Errors
    ///
    /// Fails when an embedded formula fails, or when `variables` is not a dictionary with string
    /// keys.
    pub fn string_fmt(arguments: &[EvalValue], formula: &mut FormulaEngine, env: &Env) -> Result<EvalValue> {
        expect_arity_between("fmt", arguments.len(), 1, 2)?;
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `fmt` when allocations are not allowed")));
        }
        let Some(EvalValue::String(fmtstr)) = arguments.get(0) else {
            bail!(Type, "The first argument to fmt must be a string.");
        };
        let local_env = match arguments.get(1) {
            None => Env::new().with_parent(env),
            Some(EvalValue::Object(obj)) => {
                let mut map = IndexMap::new();
                for (k, v) in obj.iter() {
                    match &k.0 {
                        EvalValue::String(key) => {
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
        Ok(EvalValue::String(res))
    }

    /// Returns a substring of a string, given start and end indices.
    pub fn string_slice(arguments: &[EvalValue], formula: &mut FormulaEngine, env: &Env) -> Result<EvalValue> {
        expect_arity("slice", arguments, 3)?;
        if !formula.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to use `slice` when allocations are not allowed")));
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
        Ok(EvalValue::String(result.into()))
    }

    // ---- Number Methods ----
    /// Methods of integers, called as `n.name(...)`: `abs`, `pow`, `divmod`, the math
    /// functions, ...
    pub static INT_METHODS: Lazy<IndexMap<Arc<str>, EvalValue>> = Lazy::new(|| {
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
    pub static FLOAT_METHODS: Lazy<IndexMap<Arc<str>, EvalValue>> = Lazy::new(|| {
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
    fn int_argument(name: &str, arguments: &[EvalValue]) -> Result<i64> {
        match arguments.first() {
            Some(EvalValue::Int(value)) => Ok(*value),
            _ => bail!(Type, "{name} requires an integer as its first argument"),
        }
    }

    /// Returns the method's receiver as a float (strictly: integers are refused).
    fn float_argument(name: &str, arguments: &[EvalValue]) -> Result<f64> {
        match arguments.first() {
            Some(EvalValue::Float(value)) => Ok(*value),
            _ => bail!(Type, "{name} requires a float as its first argument"),
        }
    }

    /// `abs(x)`, or `x.abs()`: the absolute value, keeping the type.
    ///
    /// # Errors
    ///
    /// Overflows for the smallest integer, whose absolute value does not fit.
    pub fn number_abs(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("abs", arguments, 1)?;
        match &arguments[0] {
            EvalValue::Int(value) => Ok(EvalValue::Int(value.checked_abs().ok_or_else(|| Error::Overflow("Integer absolute value overflow".into()))?)),
            EvalValue::Float(value) => Ok(EvalValue::Float(value.abs())),
            _ => bail!(Type, "abs requires a number as its first argument"),
        }
    }
    /// `x.sign()`: `-1`, `0` or `1` as an integer. For floats, `0.0` and `-0.0` give `1` and
    /// `-1` (the sign bit), and NaN gives `0`.
    pub fn number_sign(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("sign", arguments, 1)?;
        match &arguments[0] {
            EvalValue::Int(value) => Ok(EvalValue::Int(value.signum())),
            EvalValue::Float(value) => Ok(EvalValue::Int(value.signum() as i64)),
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
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("clamp", arguments, 3)?;
        match (&arguments[0], &arguments[1], &arguments[2]) {
            (EvalValue::Int(val), EvalValue::Int(min), EvalValue::Int(max)) => {
                let (min, max) = (*min.min(max), *min.max(max));
                Ok(EvalValue::Int((*val).clamp(min, max)))
            }
            (EvalValue::Float(val), EvalValue::Float(min), EvalValue::Float(max)) => {
                let (min, max) = (min.min(*max), min.max(*max));
                if val.is_nan() || min.is_nan() || max.is_nan() {
                    bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
                }
                Ok(EvalValue::Float((*val).clamp(min, max)))
            }
            (EvalValue::Float(val), EvalValue::Int(min), EvalValue::Int(max)) => {
                let min = try_i64_to_f64(*min)?;
                let max = try_i64_to_f64(*max)?;
                let (min, max) = (min.min(max), min.max(max));
                if val.is_nan() || min.is_nan() || max.is_nan() {
                    bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
                }
                Ok(EvalValue::Float((*val).clamp(min, max)))
            }
            (EvalValue::Int(val), EvalValue::Float(min), EvalValue::Int(max)) => {
                let val = try_i64_to_f64(*val)?;
                let min = *min;
                let max = try_i64_to_f64(*max)?;
                let (min, max) = (min.min(max), min.max(max));
                if val.is_nan() || min.is_nan() || max.is_nan() {
                    bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
                }
                Ok(EvalValue::Float(val.clamp(min, max)))
            },
            (EvalValue::Int(val), EvalValue::Int(min), EvalValue::Float(max)) => {
                let val = try_i64_to_f64(*val)?;
                let min = try_i64_to_f64(*min)?;
                let max = *max;
                let (min, max) = (min.min(max), min.max(max));
                if val.is_nan() || min.is_nan() || max.is_nan() {
                    bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
                }
                Ok(EvalValue::Float(val.clamp(min, max)))
            },
            (EvalValue::Float(val), EvalValue::Float(min), EvalValue::Int(max)) => {
                let min = *min;
                let max = try_i64_to_f64(*max)?;
                let (min, max) = (min.min(max), min.max(max));
                if val.is_nan() || min.is_nan() || max.is_nan() {
                    bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
                }
                Ok(EvalValue::Float((*val).clamp(min, max)))
            },
            (EvalValue::Float(val), EvalValue::Int(min), EvalValue::Float(max)) => {
                let min = try_i64_to_f64(*min)?;
                let max = *max;
                let (min, max) = (min.min(max), min.max(max));
                if val.is_nan() || min.is_nan() || max.is_nan() {
                    bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
                }
                Ok(EvalValue::Float((*val).clamp(min, max)))
            },
            (EvalValue::Int(val), EvalValue::Float(min), EvalValue::Float(max)) => {
                let val = try_i64_to_f64(*val)?;
                let min = *min;
                let max = *max;
                let (min, max) = (min.min(max), min.max(max));
                if min.is_nan() || max.is_nan() {
                    bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
                }
                Ok(EvalValue::Float(val.clamp(min, max)))
            },
            _ => bail!(Type, "clamp requires a numbers as arguments"),
        }
    }
    /// `t.lerp(start, end)`: linear interpolation, `start + (end - start) * t`, as a float.
    /// `t` is not clamped, so values outside `[0, 1]` extrapolate.
    pub fn number_lerp(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("lerp", arguments, 3)?;
        let factor = match &arguments[0] {
            EvalValue::Int(val) => try_i64_to_f64(*val)?,
            EvalValue::Float(val) => *val,
            _ => bail!(Type, "lerp requires a number as the first argument"),
        };
        let start = match &arguments[1] {
            EvalValue::Int(val) => try_i64_to_f64(*val)?,
            EvalValue::Float(val) => *val,
            _ => bail!(Type, "lerp requires a number as the second argument"),
        };
        let end = match &arguments[2] {
            EvalValue::Int(val) => try_i64_to_f64(*val)?,
            EvalValue::Float(val) => *val,
            _ => bail!(Type, "lerp requires a number as the third argument"),
        };
        Ok(EvalValue::Float(start + (end - start) * factor))
    }

    /// `pow(base, exponent)` or `pow(base, exponent, modulo)`, or `x.pow(...)`: `base ** exponent`,
    /// optionally reduced modulo `modulo` (integers only, computed without building the full
    /// power).
    pub fn number_pow(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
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
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("divmod", arguments, 2)?;
        let value = int_argument("divmod", arguments)?;
        let divisor = arguments[1].to_i64()?;
        if divisor == 0 {
            bail!(DivisionByZero, "divmod cannot divide by zero")
        }
        let mut quo = value.checked_div(divisor).ok_or_else(|| Error::Overflow("Overflow in integer divmod operation".into()))?;
        let mut rem = value.checked_rem(divisor).ok_or_else(|| Error::Overflow("Overflow in integer divmod operation".into()))?;
        if rem != 0 && (value < 0) != (divisor < 0) {
            quo -= 1;
            rem += divisor;
        }
        Ok(EvalValue::Array(
            vec![
                EvalValue::Int(quo),
                EvalValue::Int(rem),
            ]
            .into(),
        ))
    }
    /// Performs integer division and returns the quotient and remainder as `[quotient, remainder]`.
    /// The quotient is rounded toward zero (truncated).
    /// The remainder can be negative when the dividend is negative.
    pub fn int_tdivmod(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("tdivmod", arguments, 2)?;
        let value = int_argument("tdivmod", arguments)?;
        let divisor = arguments[1].to_i64()?;
        if divisor == 0 {
            bail!(DivisionByZero, "tdivmod cannot divide by zero")
        }
        let quo = value.checked_div(divisor).ok_or_else(|| Error::Overflow("Overflow in integer tdivmod operation".into()))?;
        let rem = value.checked_rem(divisor).ok_or_else(|| Error::Overflow("Overflow in integer tdivmod operation".into()))?;
        Ok(EvalValue::Array(
            vec![
                EvalValue::Int(quo),
                EvalValue::Int(rem),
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
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("rotr", arguments, 2)?;
        let value = int_argument("rotr", arguments)?;
        let shift = match &arguments[1] {
            EvalValue::Int(i) => *i,
            _ => bail!(Type, "rotr requires an integer shift count"),
        };
        if shift < 0 {
            bail!(InvalidArgument, "rotr requires a nonnegative shift count")
        }
        let result = value.rotate_right(shift as u32);
        Ok(EvalValue::Int(result))
    }
    /// `n.rotl(shift)`: rotates the 64 bits of `n` left by `shift` places.
    ///
    /// # Errors
    ///
    /// Fails for a negative shift.
    pub fn int_rotl(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("rotl", arguments, 2)?;
        let value = int_argument("rotl", arguments)?;
        let shift = match &arguments[1] {
            EvalValue::Int(i) => *i,
            _ => bail!(Type, "rotl requires an integer shift count"),
        };
        if shift < 0 {
            bail!(InvalidArgument, "rotl requires a nonnegative shift count")
        }
        let result = value.rotate_left(shift as u32);
        Ok(EvalValue::Int(result))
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
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity_between("round", arguments.len(), 1, 2)?;
        let value = match &arguments[0] {
            EvalValue::Int(i) => return Ok(EvalValue::Int(*i)),
            EvalValue::Float(f) => *f,
            _ => bail!(Type, "round requires a numeric value"),
        };
        let digits = arguments
            .get(1)
            .map(EvalValue::to_i64)
            .transpose()?
            .unwrap_or(0);
        let rounded = python_round(value, digits)?;
        if digits <= 0 {
            Ok(EvalValue::Int(rounded as i64))
        } else {
            Ok(EvalValue::Float(rounded))
        }
    }
    /// `x.ceil()`: the smallest integer not less than `x`, as an integer. Integers are returned
    /// unchanged. Floats outside the integer range saturate, and NaN gives `0`.
    pub fn number_ceil(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("ceil", arguments, 1)?;
        if let EvalValue::Int(i) = &arguments[0] {
            return Ok(EvalValue::Int(*i));
        }
        Ok(EvalValue::Int(
            float_argument("ceil", arguments)?.ceil() as i64
        ))
    }
    /// `x.floor()`: the largest integer not greater than `x`, as an integer. Integers are
    /// returned unchanged. Floats outside the integer range saturate, and NaN gives `0`.
    pub fn number_floor(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("floor", arguments, 1)?;
        if let EvalValue::Int(i) = &arguments[0] {
            return Ok(EvalValue::Int(*i));
        }
        Ok(EvalValue::Int(
            float_argument("floor", arguments)?.floor() as i64
        ))
    }
    /// `x.bits()`: the raw IEEE-754 bit pattern of a float, as an integer. Integers are returned
    /// unchanged.
    pub fn number_bits(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("bits", arguments, 1)?;
        if let EvalValue::Int(i) = &arguments[0] {
            return Ok(EvalValue::Int(*i));
        }
        let value = float_argument("bits", arguments)?;
        Ok(EvalValue::Int(value.to_bits() as i64))
    }
    /// `x.isnan()`: whether `x` is NaN. Always `false` for integers.
    pub fn number_isnan(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("isnan", arguments, 1)?;
        let x = match arguments[0] {
            EvalValue::Float(f) => f,
            EvalValue::Int(_) => return Ok(EvalValue::Bool(false)),
            _ => return Err(Error::InvalidArgument("isnan requires a number argument".into())),
        };
        Ok(EvalValue::Bool(x.is_nan()))
    }
    /// `x.isinf()`: whether `x` is `inf` or `-inf`. Always `false` for integers.
    pub fn number_isinf(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("isinf", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Float(f) => *f,
            EvalValue::Int(_) => return Ok(EvalValue::Bool(false)),
            _ => return Err(Error::InvalidArgument("isinf requires a number argument".into())),
        };
        Ok(EvalValue::Bool(x.is_infinite()))
    }
    /// `x.isfin()`: whether `x` is neither infinite nor NaN. Always `true` for integers.
    pub fn number_isfin(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("isfin", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Float(f) => *f,
            EvalValue::Int(_) => return Ok(EvalValue::Bool(true)),
            _ => return Err(Error::InvalidArgument("isfin requires a number argument".into())),
        };
        Ok(EvalValue::Bool(x.is_finite()))
    }
    /// `x.trunc()`: `x` rounded towards zero. Floats stay floats; integers are unchanged.
    pub fn number_trunc(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("trunc", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Float(f) => *f,
            EvalValue::Int(i) => return Ok(EvalValue::Int(*i)),
            _ => return Err(Error::InvalidArgument("trunc requires a number argument".into())),
        };
        Ok(EvalValue::Float(x.trunc()))
    }
    /// `x.fract()`: the fractional part of `x`, with the sign of `x` (`-1.25` gives `-0.25`).
    /// `0.0` for integers.
    pub fn number_fract(
        arguments: &[EvalValue],
        _formula: &mut FormulaEngine,
        _env: &Env,
    ) -> Result<EvalValue> {
        expect_arity("fract", arguments, 1)?;
        let x = match &arguments[0] {
            EvalValue::Float(f) => *f,
            EvalValue::Int(_) => return Ok(EvalValue::Float(0.0)),
            _ => return Err(Error::InvalidArgument("fract requires a number argument".into())),
        };
        Ok(EvalValue::Float(x.fract()))
    }

    // ---- Type Methods ----
    /// Methods of the `int` type value: `int.min()` and `int.max()`, the integer bounds.
    pub static T_INT_METHODS: Lazy<Arc<IndexMap<Arc<str>, EvalValue>>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        build_dict(&mut map, "inttype", "min", t_int_min);
        build_dict(&mut map, "inttype", "max", t_int_max);
        Arc::new(map)
    });
    /// Methods of the `float` type value: the constants `float.pi()`, `float.e()`,
    /// `float.eps()`, `float.inf()`, `float.nan()`, `float.min()` and `float.max()`.
    pub static T_FLOAT_METHODS: Lazy<Arc<IndexMap<Arc<str>, EvalValue>>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        build_dict(&mut map, "floattype", "pi", t_float_pi);
        build_dict(&mut map, "floattype", "e", t_float_e);
        build_dict(&mut map, "floattype", "eps", t_float_eps);
        build_dict(&mut map, "floattype", "inf", t_float_inf);
        build_dict(&mut map, "floattype", "nan", t_float_nan);
        build_dict(&mut map, "floattype", "min", t_float_min);
        build_dict(&mut map, "floattype", "max", t_float_max);
        Arc::new(map)
    });
    /// Methods of the `str` type value. None yet.
    pub static T_STR_METHODS: Lazy<Arc<IndexMap<Arc<str>, EvalValue>>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        Arc::new(map)
    });
    /// Methods of the `bool` type value. None yet.
    pub static T_BOOL_METHODS: Lazy<Arc<IndexMap<Arc<str>, EvalValue>>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        Arc::new(map)
    });
    /// Methods of the `list` type value: `list.gen(n, f)`.
    pub static T_LIST_METHODS: Lazy<Arc<IndexMap<Arc<str>, EvalValue>>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        build_dict(&mut map, "listtype", "gen", t_list_gen);
        Arc::new(map)
    });
    /// Methods of the `dict` type value. None yet.
    pub static T_DICT_METHODS: Lazy<Arc<IndexMap<Arc<str>, EvalValue>>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        Arc::new(map)
    });
    /// Methods of the null type. None yet.
    pub static T_NULL_METHODS: Lazy<Arc<IndexMap<Arc<str>, EvalValue>>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        Arc::new(map)
    });
    /// Methods of the `type` type value. None yet.
    pub static T_TYPE_METHODS: Lazy<Arc<IndexMap<Arc<str>, EvalValue>>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        Arc::new(map)
    });
    /// Registry of "static" methods, called on a type value rather than an instance
    /// (`float.pi()`, `list.gen(...)`). The type value itself is passed as the first argument.
    pub static T_METHODS: Lazy<IndexMap<EvalType, Arc<IndexMap<Arc<str>, EvalValue>>>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        map.insert(EvalType::Int, Arc::clone(&T_INT_METHODS));
        map.insert(EvalType::Float, Arc::clone(&T_FLOAT_METHODS));
        map.insert(EvalType::Str, Arc::clone(&T_STR_METHODS));
        map.insert(EvalType::Bool, Arc::clone(&T_BOOL_METHODS));
        map.insert(EvalType::List, Arc::clone(&T_LIST_METHODS));
        map.insert(EvalType::Dict, Arc::clone(&T_DICT_METHODS));
        map.insert(EvalType::Null, Arc::clone(&T_NULL_METHODS));
        map.insert(EvalType::Type, Arc::clone(&T_TYPE_METHODS));
        map
    });

    /// `float.pi()`: the constant π.
    pub fn t_float_pi(arguments: &[EvalValue], _engine: &mut FormulaEngine, _env: &Env) -> Result<EvalValue> {
        expect_arity("pi", arguments, 1)?;
        Ok(EvalValue::Float(std::f64::consts::PI))
    }
    /// `float.e()`: Euler's number.
    pub fn t_float_e(arguments: &[EvalValue], _engine: &mut FormulaEngine, _env: &Env) -> Result<EvalValue> {
        expect_arity("e", arguments, 1)?;
        Ok(EvalValue::Float(std::f64::consts::E))
    }
    /// `float.eps()`: the machine epsilon of floats.
    pub fn t_float_eps(arguments: &[EvalValue], _engine: &mut FormulaEngine, _env: &Env) -> Result<EvalValue> {
        expect_arity("eps", arguments, 1)?;
        Ok(EvalValue::Float(f64::EPSILON))
    }
    /// `float.inf()`: positive infinity.
    pub fn t_float_inf(arguments: &[EvalValue], _engine: &mut FormulaEngine, _env: &Env) -> Result<EvalValue> {
        expect_arity("inf", arguments, 1)?;
        Ok(EvalValue::Float(f64::INFINITY))
    }
    /// `float.nan()`: a NaN value.
    pub fn t_float_nan(arguments: &[EvalValue], _engine: &mut FormulaEngine, _env: &Env) -> Result<EvalValue> {
        expect_arity("nan", arguments, 1)?;
        Ok(EvalValue::Float(f64::NAN))
    }
    /// `float.min()`: the most negative finite float (not the smallest positive one).
    pub fn t_float_min(arguments: &[EvalValue], _engine: &mut FormulaEngine, _env: &Env) -> Result<EvalValue> {
        expect_arity("min", arguments, 1)?;
        Ok(EvalValue::Float(f64::MIN))
    }
    /// `float.max()`: the largest finite float.
    pub fn t_float_max(arguments: &[EvalValue], _engine: &mut FormulaEngine, _env: &Env) -> Result<EvalValue> {
        expect_arity("max", arguments, 1)?;
        Ok(EvalValue::Float(f64::MAX))
    }
    /// `int.min()`: the smallest integer, `-2**63`.
    pub fn t_int_min(arguments: &[EvalValue], _engine: &mut FormulaEngine, _env: &Env) -> Result<EvalValue> {
        expect_arity("min", arguments, 1)?;
        Ok(EvalValue::Int(i64::MIN))
    }
    /// `int.max()`: the largest integer, `2**63 - 1`.
    pub fn t_int_max(arguments: &[EvalValue], _engine: &mut FormulaEngine, _env: &Env) -> Result<EvalValue> {
        expect_arity("max", arguments, 1)?;
        Ok(EvalValue::Int(i64::MAX))
    }
    // TODO gen for lists
    /// `list.gen(n, f)`: `[f(0), f(1), ..., f(n - 1)]`, like the global `genlist(n, f)`.
    ///
    /// # Errors
    ///
    /// Fails when `n` is negative or not an integer, `f` is not a function, or a call to `f` fails.
    pub fn t_list_gen(arguments: &[EvalValue], engine: &mut FormulaEngine, env: &Env) -> Result<EvalValue> {
        expect_arity("gen", arguments, 3)?;
        let EvalValue::Int(n) = arguments[1] else {
            return Err(Error::InvalidArgument("gen expects a positive integer as its second argument".into()));
        };
        if n < 0 {
            return Err(Error::InvalidArgument("gen expects a positive integer as its second argument".into()));
        }
        let EvalValue::Func(func) = &arguments[2] else {
            return Err(Error::InvalidArgument("gen expects a function as its third argument".into()));
        };
        // Same body as the global `genlist`, which reserves the list through the engine so
        // a huge `n` fails with `AllocationLimit` / `AllocationFailed` instead of aborting
        // the process (`Vec::with_capacity` aborts when the allocation is refused).
        genlist(&arguments[1..], engine, env)
    }

    /// Every built-in function, keyed by its unique built-in name: globals under their own
    /// name (`sum`), methods as `{type}_{method}` (`list_sum`), type methods as
    /// `{type}type_{method}` (`floattype_pi`).
    ///
    /// Used to restore built-ins when deserializing values ([`super::FunctionSerializer::Builtin`]).
    /// A built-in registered by a host is not in it, so a value holding one cannot be
    /// deserialized.
    pub static ALL_BUILTINS: Lazy<IndexMap<Arc<str>, EvalValue>> = Lazy::new(|| {
        let mut map = IndexMap::new();
        insert_registry(&mut map, &GLOBAL_ENV.vars);
        insert_registry(&mut map, &ARRAY_METHODS);
        insert_registry(&mut map, &OBJECT_METHODS);
        insert_registry(&mut map, &STRING_METHODS);
        insert_registry(&mut map, &INT_METHODS);
        insert_registry(&mut map, &FLOAT_METHODS);
        // insert type static methods
        for dict in T_METHODS.values() {
            insert_registry(&mut map, dict);
        }
        map
    });
    
}
