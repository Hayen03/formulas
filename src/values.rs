use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::sync::Arc;
use serde::de::{Error as DeError};
use std::sync::LazyLock as Lazy;
use std::hash::Hash;

use crate::{builtins, engine::{CallName, Engine}, env::Env, err::{Error, Result, ResultContext, bail, error}, expr::Expr, func::{Function, FunctionSerializer}, utils::{checked_floor_div_float, checked_floor_div_mod, expect_arity, normalize_index, text_size_bound}};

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
pub enum Type {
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

impl Type {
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
    pub fn convert(self, value: &Value) -> Result<Value> {
        match (self, value) {
            (Self::Type, _) => Ok(Value::Type(value.value_type())),
            (Self::Bool, _) => Ok(Value::Bool(value.truthy())),
            (Self::Int, _) => Ok(Value::Int(value.to_i64()?)),
            (Self::Float, _) => Ok(Value::Float(value.to_f64()?)),
            (Self::Str, _) => Ok(Value::String(value.to_string().into())),
            (Self::Null, Value::Null)
            | (Self::List, Value::List(_))
            | (Self::Dict, Value::Dict(_))
            | (Self::Func, Value::Func(_)) => Ok(value.clone()),
            (Self::List, Value::String(text)) => Ok(Value::List(
                text.chars().map(|ch| Value::String(ch.to_string().into())).collect(),
            )),
            (Self::List, Value::Dict(entries)) => Ok(Value::List(
                entries.keys().cloned().map(|key| key.0).collect(),
            )),
            (Self::Dict, Value::List(entries)) => {
                let mut result = IndexMap::new();
                for entry in entries.iter() {
                    let Value::List(pair) = entry else {
                        bail!(Type, "dict requires a list of [key, value] pairs");
                    };
                    let [key, value] = pair.as_ref() else {
                        bail!(Type, "dict requires [key, value] pairs");
                    };
                    result.insert(Key(key.clone()), value.clone());
                }
                Ok(Value::Dict(Arc::new(result)))
            }
            _ => bail!(Type, "Cannot convert {} to {}", value.diagnostic(), self.name()),
        }
    }

    /// Like [`convert`](Self::convert), but refuses the conversions that allocate when the
    /// engine forbids allocations.
    pub fn checked_convert(self, value: &Value, engine: &Engine) -> Result<Value> {
        self.check_alloc(value, engine)?;
        self.convert(value)
    }

    /// Refuses converting `value` to this type when that allocates and the engine forbids it.
    fn check_alloc(self, value: &Value, engine: &Engine) -> Result<()> {
        match (self, value) {
            (Self::Str, _) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to convert to a str when allocation are not allowed"))),
            (Self::List, Value::String(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to convert a str to a list when allocation are not allowed"))),
            (Self::List, Value::Dict(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to convert a dict to a list when allocation are not allowed"))),
            (Self::Dict, Value::List(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to convert a list to a dict when allocation are not allowed"))),
            _ => Ok(()),
        }
    }
}


/// Writes the type as formula source: its name, except the null type, which is written
/// `type(null)` so that a formatted AST does not turn it into the null *value*.
impl std::fmt::Display for Type {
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
pub struct Key(pub Value);
/// Hashes the wrapped value consistently with [`EvalKey`]'s equality: all NaNs hash alike,
/// and so do `0.0` and `-0.0`.
impl Hash for Key {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

/// Key equality is *strict* ([`EvalValue::total_strict_eq`]): `1`, `1.0` and `true` are
/// three different keys, while NaN equals NaN.
impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_strict_eq(&other.0)
    }
}
impl Eq for Key {}
impl Value {
    /// Feeds the value into `state` for use as a dictionary key.
    ///
    /// Each variant writes a distinct tag byte first, so values of different types never
    /// collide by construction. NaNs and signed zeros are normalized to match
    /// [`total_strict_eq`](Self::total_strict_eq). Dictionaries hash their entries in sorted
    /// key order, so two dictionaries with the same entries hash alike whatever their insertion
    /// order. Functions hash by identity (the address of their shared allocation).
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            Value::Null => {
                state.write_u8(0);
            }
            Value::Bool(b) => {
                state.write_u8(1);
                b.hash(state);
            }
            Value::Int(i) => {
                state.write_u8(2);
                i.hash(state);
            }
            Value::Float(f) => {
                state.write_u8(3);
                if f.is_nan() {
                    f64::NAN.to_bits().hash(state);
                } else if *f == 0.0 { // for +0.0 and -0.0
                    0.0f64.to_bits().hash(state);
                } else {
                    f.to_bits().hash(state);
                }
            }
            Value::String(s) => {
                state.write_u8(4);
                s.hash(state);
            }
            Value::List(arr) => {
                state.write_u8(5);
                for item in arr.iter() {
                    item.hash(state);
                }
            }
            Value::Dict(obj) => {
                state.write_u8(6);
                // Hash each key-value pair in the object.
                let mut pairs: Vec<_> = obj.iter().collect(); 
                pairs.sort_by(|(k1, _), (k2, _)| k1.0.total_strict_cmp(&k2.0));
                for (key, value) in pairs {
                    key.hash(state);
                    value.hash(state);
                }
            }
            Value::Func(func) => {
                state.write_u8(7);
                Arc::as_ptr(func).hash(state);
            }
            Value::Type(t) => {
                state.write_u8(8);
                t.hash(state);
            }
        }
    }
}
/// Writes the key as formula source ([`EvalValue::repr`]), so string keys appear quoted.
impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.repr())
    }
}

/// Builds a key from anything that converts into an [`EvalValue`], e.g. `EvalKey::from("name")`.
impl<T> From<T> for Key where Value: From<T> {
    fn from(value: T) -> Self {
        Key(Value::from(value))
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
pub enum Value {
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
    List(Arc<[Value]>),
    /// An immutable dictionary that remembers insertion order.
    Dict(Arc<IndexMap<Key, Value>>),
    /// A callable: a built-in or a user closure.
    Func(Arc<Function>),
    /// A type value such as `int`, which converts its argument when called.
    Type(Type),
}
/// Formula equality (`==`): numbers compare by value across `int`, `float` and `bool`
/// (so `1 == 1.0 == true`), NaN is not equal to itself, lists and dictionaries compare
/// element by element, and functions compare by definition. Values of otherwise unrelated
/// types are never equal.
///
/// For the stricter equality used by dictionary keys, see [`EvalValue::total_strict_eq`].
impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Value::Null, Value::Null) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Int(a), Value::Float(b)) => cmp_int_float(*a, *b) == Ordering::Equal,
            (Value::Int(a), Value::Bool(true)) => *a == 1,
            (Value::Int(a), Value::Bool(false)) => *a == 0,
            (Value::Bool(true), Value::Int(b)) => *b == 1,
            (Value::Bool(false), Value::Int(b)) => *b == 0,
            (Value::Float(a), Value::Bool(true)) => *a == 1.0,
            (Value::Float(a), Value::Bool(false)) => *a == 0.0,
            (Value::Bool(true), Value::Float(b)) => *b == 1.0,
            (Value::Bool(false), Value::Float(b)) => *b == 0.0,
            (Value::Float(a), Value::Int(b)) => cmp_int_float(*b, *a) == Ordering::Equal,
            (Value::String(a), Value::String(b)) => a == b,
            (Value::List(a), Value::List(b)) => a == b,
            (Value::Dict(a), Value::Dict(b)) => a == b,
            (Value::Func(a), Value::Func(b)) => a == b,
            (Value::Type(a), Value::Type(b)) => a == b,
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
impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => a.partial_cmp(b),
            (Value::Float(a), Value::Float(b)) => a.partial_cmp(b),
            (Value::Int(a), Value::Float(b)) => cmp_int_float(*a, *b).into(),
            (Value::Float(a), Value::Int(b)) => cmp_int_float(*b, *a).reverse().into(),
            (Value::String(a), Value::String(b)) => a.partial_cmp(b),
            (Value::Bool(a), Value::Bool(b)) => a.partial_cmp(b),
            (Value::Null, Value::Null) => Some(Ordering::Equal),
            (Value::Type(a), Value::Type(b)) => a.partial_cmp(b),
            (Value::List(a), Value::List(b)) => a.partial_cmp(b),
            (Value::Int(a), Value::Bool(true)) => (*a).partial_cmp(&1),
            (Value::Int(a), Value::Bool(false)) => (*a).partial_cmp(&0),
            (Value::Bool(true), Value::Int(b)) => (1).partial_cmp(b),
            (Value::Bool(false), Value::Int(b)) => (0).partial_cmp(b),
            (Value::Float(a), Value::Bool(true)) => (*a).partial_cmp(&1.0),
            (Value::Float(a), Value::Bool(false)) => (*a).partial_cmp(&0.0),
            (Value::Bool(true), Value::Float(b)) => (1.0).partial_cmp(b),
            (Value::Bool(false), Value::Float(b)) => (0.0).partial_cmp(b),
            _ => None,
        }
    }
}
/// Lets host code compare a value directly with an integer, e.g. `value > 3`.
/// Only numbers and booleans are comparable; anything else gives `None`.
impl PartialOrd<i64> for Value {
    fn partial_cmp(&self, other: &i64) -> Option<Ordering> {
        match self {
            Value::Int(a) => a.partial_cmp(other),
            Value::Float(a) => cmp_int_float(*other, *a).reverse().into(),
            Value::Bool(true) => (1).partial_cmp(other),
            Value::Bool(false) => (0).partial_cmp(other),
            _ => None,
        }
    }
}
/// Mirror of `PartialOrd<i64> for EvalValue`, so the integer can be on the left.
impl PartialOrd<Value> for i64 {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        return other.partial_cmp(self).map(|o| o.reverse());
    }
}
/// Mirror of `PartialEq<i64> for EvalValue`.
impl PartialEq<Value> for i64 {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}
/// `value == 3` from host code. Numbers compare by value, but a boolean equals every
/// integer with the same truthiness: `EvalValue::Bool(true) == 5` holds here, whereas in a
/// formula only `1` equals `true`.
impl PartialEq<i64> for Value {
    fn eq(&self, other: &i64) -> bool {
        match self {
            Value::Int(a) => a == other,
            Value::Float(a) => cmp_int_float(*other, *a) == Ordering::Equal,
            Value::Bool(true) => *other != 0,
            Value::Bool(false) => *other == 0,
            _ => false,
        }
    }
}
/// Lets host code compare a value directly with a float, e.g. `value < 0.5`.
impl PartialOrd<f64> for Value {
    fn partial_cmp(&self, other: &f64) -> Option<Ordering> {
        match self {
            Value::Int(a) => cmp_int_float(*a, *other).into(),
            Value::Float(a) => a.partial_cmp(other),
            Value::Bool(true) => (1.0).partial_cmp(other),
            Value::Bool(false) => (0.0).partial_cmp(other),
            _ => None,
        }
    }
}
/// `value == 0.5` from host code. Numbers compare by value, but a boolean equals every
/// float with the same truthiness (`true` equals `2.5`), unlike formula `==`.
impl PartialEq<f64> for Value {
    fn eq(&self, other: &f64) -> bool {
        match self {
            Value::Int(a) => cmp_int_float(*a, *other) == Ordering::Equal,
            Value::Float(a) => *a == *other,
            Value::Bool(true) => *other != 0.0,
            Value::Bool(false) => *other == 0.0,
            _ => false,
        }
    }
}
/// Mirror of `PartialOrd<f64> for EvalValue`.
impl PartialOrd<Value> for f64 {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        return other.partial_cmp(self).map(|o| o.reverse());
    }
}
/// Mirror of `PartialEq<f64> for EvalValue`.
impl PartialEq<Value> for f64 {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}
/// Lets host code compare a value directly with a boolean. Numbers are compared by their
/// truthiness (`false < true`), so `5` compares equal to `true`. Other values give `None`.
impl PartialOrd<bool> for Value {
    fn partial_cmp(&self, other: &bool) -> Option<Ordering> {
        match self {
            Value::Bool(a) => a.partial_cmp(other),
            Value::Int(a) => (*a != 0).partial_cmp(other),
            Value::Float(a) => (*a != 0.0).partial_cmp(other),
            _ => None,
        }
    }
}
/// `value == true` from host code. Numbers are compared by truthiness, so every nonzero
/// number equals `true`. This is looser than formula `==`, where only `1` equals `true`.
impl PartialEq<bool> for Value {
    fn eq(&self, other: &bool) -> bool {
        match self {
            Value::Bool(a) => a == other,
            Value::Int(a) => (*a != 0) == *other,
            Value::Float(a) => (*a != 0.0) == *other,
            _ => false,
        }
    }
}
/// Mirror of `PartialOrd<bool> for EvalValue`.
impl PartialOrd<Value> for bool {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        return other.partial_cmp(self).map(|o| o.reverse());
    }
}
/// Mirror of `PartialEq<bool> for EvalValue`.
impl PartialEq<Value> for bool {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}
/// Lets host code compare a string value with a `&str`; other values give `None`.
impl PartialOrd<str> for Value {
    fn partial_cmp(&self, other: &str) -> Option<Ordering> {
        match self {
            Value::String(a) => (**a).partial_cmp(other),
            _ => None,
        }
    }
}
/// `value == *"text"` from host code; only string values can be equal.
impl PartialEq<str> for Value {
    fn eq(&self, other: &str) -> bool {
        match self {
            Value::String(a) => **a == *other,
            _ => false,
        }
    }
}
/// Mirror of `PartialOrd<str> for EvalValue`.
impl PartialOrd<Value> for str {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        return other.partial_cmp(self).map(|o| o.reverse());
    }
}
/// Mirror of `PartialEq<str> for EvalValue`.
impl PartialEq<Value> for str {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}
/// A readable rendering close to formula syntax: strings in double quotes (without
/// escaping), floats always with a decimal point (`2.0`), `inf`/`-inf`/`nan` by name,
/// lists as `[a, b]` and dictionaries as `{"key": value}`.
///
/// This is not guaranteed to parse back. Use [`EvalValue::repr`] for valid, escaped
/// formula source and [`EvalValue::display`] for user-facing text without quotes.
impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::Null => write!(f, "null"),
            Value::Bool(value) => write!(f, "{}", value),
            Value::Int(value) => write!(f, "{}", value),
            Value::Float(value) => {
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
            Value::String(value) => write!(f, "\"{}\"", value),
            Value::List(values) => {
                let strings: Vec<String> = values.iter().map(|v| v.to_string()).collect();
                write!(f, "[{}]", strings.join(", "))
            }
            Value::Dict(values) => {
                let strings: Vec<String> = values
                    .iter()
                    .map(|(k, v)| format!("\"{}\": {}", &k.0, v))
                    .collect();
                write!(f, "{{{}}}", strings.join(", "))
            }
            Value::Func(func) => write!(f, "{func}"),
            Value::Type(value_type) => write!(f, "{value_type}"),
        }
    }
}

/// Formats positional arguments for a call-site error without losing their values or types.
pub(crate) fn diagnostic_arguments(arguments: &[Value]) -> String {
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
pub(crate) fn diagnostic_expression(expression: &Expr) -> String {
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
impl<'de> Deserialize<'de> for Value {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let deser = ValueSerializer::deserialize(deserializer)?;
        Self::try_from(deser).map_err(|err| <D as serde::Deserializer<'de>>::Error::custom(err))
    }
}
/// Serializes through [`EvalValueSerializer`], which represents non-finite floats
/// explicitly and stores built-ins by name, so every value round-trips with any serde format.
impl Serialize for Value {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        ValueSerializer::from(self).serialize(serializer)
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
pub enum ValueSerializer {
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
    Array(Box<[ValueSerializer]>),
    /// A dictionary as an ordered list of key/value pairs, so non-string keys survive formats
    /// whose maps only accept string keys.
    Object(Box<[DictSerializer]>),
    /// A function: either a closure with its captures, or a built-in by name.
    Func(Box<FunctionSerializer>),
    Type(Type),
}
/// Converts a runtime value, splitting non-finite floats into their own variants and
/// replacing built-in function pointers by their names. This copies the whole value.
impl From<&Value> for ValueSerializer {
    fn from(value: &Value) -> Self {
        match value {
            Value::Null => ValueSerializer::Null,
            Value::Bool(b) => ValueSerializer::Bool(*b),
            Value::Int(i) => ValueSerializer::Int(*i),
            Value::Float(f) => {
                if f.is_nan() {
                    return ValueSerializer::Nan;
                }
                if f.is_infinite() {
                    if f.is_sign_positive() {
                        return ValueSerializer::PosInf;
                    } else {
                        return ValueSerializer::NegInf;
                    }
                }
                ValueSerializer::Float(*f)
            },
            Value::String(s) => ValueSerializer::String(s.to_string()),
            Value::List(arr) => {
                let serialized_arr: Box<[ValueSerializer]> =
                    arr.iter().map(ValueSerializer::from).collect::<Box<[ValueSerializer]>>();
                ValueSerializer::Array(serialized_arr)
            }
            Value::Dict(obj) => {
                let serialized_obj: Box<[DictSerializer]> =
                    obj.iter()
                        .map(|(k, v)| DictSerializer { key: ValueSerializer::from(&k.0), value: ValueSerializer::from(v) })
                        .collect::<Vec<DictSerializer>>().into();
                ValueSerializer::Object(serialized_obj)
            }
            Value::Func(func) => ValueSerializer::Func(Box::new(FunctionSerializer::from(func.as_ref()))),
            Value::Type(value_type) => ValueSerializer::Type(*value_type),
        }
    }
}
/// Rebuilds a runtime value.
///
/// # Errors
///
/// Fails when a serialized built-in function is not registered in [`builtins::ALL_BUILTINS`],
/// or when a serialized closure body is not a valid expression.
impl TryFrom<ValueSerializer> for Value {
    type Error = crate::err::Error;
    fn try_from(value: ValueSerializer) -> Result<Self, crate::err::Error> {
        Ok(match value {
            ValueSerializer::Null => Value::Null,
            ValueSerializer::Bool(b) => Value::Bool(b),
            ValueSerializer::Int(i) => Value::Int(i),
            ValueSerializer::Float(f) => Value::Float(f),
            ValueSerializer::Nan => Value::Float(f64::NAN),
            ValueSerializer::PosInf => Value::Float(f64::INFINITY),
            ValueSerializer::NegInf => Value::Float(f64::NEG_INFINITY),
            ValueSerializer::Type(value_type) => Value::Type(value_type),
            ValueSerializer::String(s) => Value::String(Arc::from(s)),
            ValueSerializer::Array(arr) => {
                let deserialized_arr: Arc<[Value]> =
                    arr.into_vec().into_iter().map(|value| Value::try_from(value)).collect::<Result<Vec<Value>, crate::err::Error>>()?.into();
                Value::List(deserialized_arr)
            }
            ValueSerializer::Object(obj) => {
                let deserialized_obj: Arc<IndexMap<Key, Value>> =
                    obj.into_iter()
                        .map(|DictSerializer { key, value }| Ok((Key(Value::try_from(key)?), Value::try_from(value)?)))
                        .collect::<Result<IndexMap<Key, Value>, crate::err::Error>>()?.into();
                Value::Dict(deserialized_obj)
            }
            ValueSerializer::Func(func) => {
                let func = Function::try_from(*func)?;
                Value::Func(Arc::new(func))
            }
        })
    }
}

/// One dictionary entry of an [`EvalValueSerializer::Object`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DictSerializer {
    /// The entry's key, which can be any value.
    pub key: ValueSerializer,
    /// The entry's value.
    pub value: ValueSerializer,
}

/// Equality defined by the total order ([`Ord`]), so it is consistent with sorting and
/// hashing: NaN equals NaN, `0.0` equals `-0.0`, and all functions are equal.
impl PartialEq for ValueSerializer {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for ValueSerializer {}
/// Hashing consistent with [`Ord`]: each variant writes a distinct tag, dictionaries hash
/// their entries in sorted order, and functions hash only their tag (they are all equal).
impl std::hash::Hash for ValueSerializer {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            ValueSerializer::Null => {
                state.write_u8(0);
            }
            ValueSerializer::Bool(value) => {
                state.write_u8(1);
                state.write_u8(*value as u8);
            }
            ValueSerializer::Int(value) => {
                state.write_u8(2);
                state.write_i64(*value);
            }
            ValueSerializer::Float(value) => {
                state.write_u8(3);
                state.write_u64(value.to_bits());
            }
            ValueSerializer::Nan => {
                state.write_u8(4);
            }
            ValueSerializer::PosInf => {
                state.write_u8(5);
            }
            ValueSerializer::NegInf => {
                state.write_u8(6);
            }
            ValueSerializer::Type(value) => {
                state.write_u8(7);
                value.hash(state);
            }
            ValueSerializer::String(value) => {
                state.write_u8(8);
                value.hash(state);
            }
            ValueSerializer::Array(value) => {
                state.write_u8(9);
                for item in value {
                    item.hash(state);
                }
            }
            ValueSerializer::Object(value) => {
                state.write_u8(10);
                let mut sorted = value.iter().collect::<Vec<_>>();
                sorted.sort();
                for obj in sorted {
                    obj.hash(state);
                }
            }
            ValueSerializer::Func(_) => {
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
impl Ord for ValueSerializer {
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
impl PartialOrd for ValueSerializer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Value {

    /// Returns whether this value is considered true by formula semantics.
    pub fn truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(value) => *value,
            Self::Int(value) => *value != 0,
            Self::Float(value) => *value != 0.0,
            Self::String(value) => !value.is_empty(),
            Self::List(value) => !value.is_empty(),
            Self::Dict(value) => !value.is_empty(),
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
            Self::List(values) => format!(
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
            Self::Dict(values) => format!(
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
            Self::List(values) => {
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
            Self::Dict(entries) => {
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
            Self::List(_) => LIST.clone(),
            Self::Dict(_) => DICT.clone(),
            Self::Func(_) => FUNCTION.clone(),
            Self::Type(_) => TYPE.clone(),
        }
    }

    /// Returns the first-class type represented by `type(value)` in formulas.
    pub fn value_type(&self) -> Type {
        match self {
            Self::Null => Type::Null,
            Self::Bool(_) => Type::Bool,
            Self::Int(_) => Type::Int,
            Self::Float(_) => Type::Float,
            Self::String(_) => Type::Str,
            Self::List(_) => Type::List,
            Self::Dict(_) => Type::Dict,
            Self::Func(_) => Type::Func,
            Self::Type(_) => Type::Type,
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
    pub(crate) fn direct_member(
        &self,
        member: &Value,
    ) -> Result<Option<Value>> {
        match (self, member) {
            (Self::Dict(values), key) => Ok(values.get(&Key(key.clone())).cloned()),
            /*
            (Self::Object(values), Self::Int(key)) => {
                Ok(values.get(key.to_string().as_str()).cloned())
            }
            */
            (Self::List(values), Self::Int(index)) => {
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
    pub fn method_registry(&self) -> Option<&'static IndexMap<Arc<str>, Value>> {
        match self {
            Self::List(_) => Some(&*builtins::ARRAY_METHODS),
            Self::Dict(_) => Some(&*builtins::OBJECT_METHODS),
            Self::String(_) => Some(&*builtins::STRING_METHODS),
            Self::Int(_) => Some(&*builtins::INT_METHODS),
            Self::Float(_) => Some(&*builtins::FLOAT_METHODS),
            Self::Type(t) => {
                builtins::T_METHODS.get(t).map(|reg| &**reg)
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
        member: &Value,
    ) -> Result<Value> {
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
        arguments: &[Value],
        formula: &mut Engine,
        env: &Env,
    ) -> Result<Value> {
        match self {
            Self::Type(value_type) => formula.with_call_frame(CallName::Static(value_type.name()), |formula| {
                expect_arity(value_type.name(), arguments, 1)?;
                value_type.check_alloc(&arguments[0], formula)?;
                match (value_type, &arguments[0]) {
                    (Type::Str, value) => {
                        formula.charge_text(value)?;
                    }
                    (Type::List, Value::String(text)) => {
                        formula.charge_items::<Value>(text.len())?;
                    }
                    (Type::List, Value::Dict(entries)) => {
                        formula.charge_items::<Value>(entries.len())?;
                    }
                    (Type::Dict, Value::List(entries)) => {
                        formula.charge_items::<(Key, Value, u64)>(entries.len())?;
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
            (Self::List(a), Self::List(b)) => {
                Ok(Self::List(a.iter().chain(b.iter()).cloned().collect()))
            }
            (Self::Dict(a), Self::Dict(b)) => {
                let mut merged = a.clone();
                Arc::make_mut(&mut merged).extend((**b).clone());
                Ok(Self::Dict(merged))
            }
            _ => bail!(Type,
                "Cannot add {} and {}: both values must be compatible numbers, two strings, two lists, or two dictionaries",
                self.diagnostic(),
                other.diagnostic()
            ),
        }
    }
    /// Like [`try_add`](Self::try_add), but checks the engine's allocation policy for str, list, and dict (concatenations).
    pub fn checked_try_add(&self, other: &Self, engine: &Engine) -> Result<Self> {
        match (self, other) {
            (Self::List(_), Self::List(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to concatenate lists when allocations are not allowed"))),
            (Self::String(_), Self::String(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to concatenate strs when allocations are not allowed"))),
            (Self::Dict(_), Self::Dict(_)) if !engine.allow_alloc => Err(Error::ForbiddenAllocation(Some("Attempted to concatenate dicts when allocations are not allowed"))),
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
            (Self::Bool(a), Self::Bool(b)) => Ok(Value::Int(if *a && *b {1} else {0})),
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
            (Self::List(arr), Self::Int(b))
            | (Self::Int(b), Self::List(arr)) => {
                if *b < 0 {
                    bail!(InvalidArgument,
                        "Cannot multiply {} by {}: an array repetition count cannot be negative",
                        self.diagnostic(),
                        other.diagnostic()
                    );
                }
                if *b == 1 {
                    Ok(Self::List(arr.clone()))
                } else {
                    let n = arr.len() as u128 * (*b as u128);
                    if n > usize::MAX as u128 {
                        bail!(InvalidArgument,
                            "Cannot multiply {} by {}: resulting array would be too large",
                            self.diagnostic(),
                            other.diagnostic()
                        );
                    }
                    Ok(Self::List(arr.iter().cloned().cycle().take(arr.len() * (*b as usize)).collect()))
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
    pub fn checked_try_mul(&self, other: &Self, engine: &Engine) -> Result<Self> {
        match (self, other) {
            (Self::String(_), Self::Int(count)) if *count != 1 && !engine.allow_alloc => {Err(Error::ForbiddenAllocation(Some("Attempted to repeat a str when allocations are not allowed")))},
            (Self::Int(count), Self::String(_)) if *count != 1 && !engine.allow_alloc => {Err(Error::ForbiddenAllocation(Some("Attempted to repeat a str when allocations are not allowed")))},
            (Self::List(_), Self::Int(count)) if *count != 1 && !engine.allow_alloc => {Err(Error::ForbiddenAllocation(Some("Attempted to repeat a list when allocations are not allowed")))},
            (Self::Int(count), Self::List(_)) if *count != 1 && !engine.allow_alloc => {Err(Error::ForbiddenAllocation(Some("Attempted to repeat a list when allocations are not allowed")))},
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
            (Value::Int(a), Value::Int(b)) => a.cmp(b),
            (Value::Float(a), Value::Float(b)) => {
                if a.is_nan() && b.is_nan() {
                    Ordering::Equal
                } else if *a == 0.0 && *b == 0.0 {
                    Ordering::Equal
                } else {
                    a.total_cmp(b)
                }
            },
            (Value::Int(a), Value::Float(b)) => cmp_int_float(*a, *b).into(),
            (Value::Float(a), Value::Int(b)) => cmp_int_float(*b, *a).reverse().into(),
            (Value::String(a), Value::String(b)) => a.cmp(b),
            (Value::Bool(a), Value::Bool(b)) => a.cmp(b),
            (Value::Null, Value::Null) => Ordering::Equal,
            (Value::List(a), Value::List(b)) => {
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
            (Value::Dict(a), Value::Dict(b)) => {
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
            (Value::Int(a), Value::Bool(true)) => (*a).cmp(&1),
            (Value::Int(a), Value::Bool(false)) => (*a).cmp(&0),
            (Value::Bool(true), Value::Int(b)) => (1).cmp(b),
            (Value::Bool(false), Value::Int(b)) => (0).cmp(b),
            (Value::Float(a), Value::Bool(true)) => (*a).total_cmp(&1.0),
            (Value::Float(a), Value::Bool(false)) => (*a).total_cmp(&0.0),
            (Value::Bool(true), Value::Float(b)) => (1.0f64).total_cmp(b),
            (Value::Bool(false), Value::Float(b)) => (0.0f64).total_cmp(b),
            (Value::Null, _) => Ordering::Less,
            (_, Value::Null) => Ordering::Greater,
            (Value::Int(_), _) => Ordering::Less,
            (_, Value::Int(_)) => Ordering::Greater,
            (Value::Bool(_), _) => Ordering::Less,
            (_, Value::Bool(_)) => Ordering::Greater,
            (Value::Float(_), _) => Ordering::Less,
            (_, Value::Float(_)) => Ordering::Greater,
            (Value::String(_), _) => Ordering::Less,
            (_, Value::String(_)) => Ordering::Greater,
            (Value::List(_), _) => Ordering::Less,
            (_, Value::List(_)) => Ordering::Greater,
            (Value::Dict(_), _) => Ordering::Less,
            (_, Value::Dict(_)) => Ordering::Greater,
            (Value::Func(_), Value::Func(_)) => Ordering::Equal,
            (Value::Func(_), Value::Type(_)) => Ordering::Less,
            (Value::Type(_), Value::Func(_)) => Ordering::Greater,
            (Value::Type(a), Value::Type(b)) => a.cmp(b),
        }
    }
    /// similar to `total_cmp` but with stricter rules for numbers and bools
    /// 
    /// Values of different types are compared according to a predefined ordering:
    /// null < bool < float < int < string < array < dict < func
    pub fn total_strict_cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => a.cmp(b),
            (Value::Float(a), Value::Float(b)) => {
                if a.is_nan() && b.is_nan() {
                    Ordering::Equal
                } else if *a == 0.0 && *b == 0.0 {
                    Ordering::Equal
                } else {
                    a.total_cmp(b)
                }
            },
            (Value::String(a), Value::String(b)) => a.cmp(b),
            (Value::Bool(a), Value::Bool(b)) => a.cmp(b),
            (Value::Null, Value::Null) => Ordering::Equal,
            (Value::List(a), Value::List(b)) => {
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
            (Value::Dict(a), Value::Dict(b)) => {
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
            (Value::Null, _) => Ordering::Less,
            (_, Value::Null) => Ordering::Greater,
            (Value::Bool(_), _) => Ordering::Less,
            (_, Value::Bool(_)) => Ordering::Greater,
            (Value::Float(_), _) => Ordering::Less,
            (_, Value::Float(_)) => Ordering::Greater,
            (Value::Int(_), _) => Ordering::Less,
            (_, Value::Int(_)) => Ordering::Greater,
            (Value::String(_), _) => Ordering::Less,
            (_, Value::String(_)) => Ordering::Greater,
            (Value::List(_), _) => Ordering::Less,
            (_, Value::List(_)) => Ordering::Greater,
            (Value::Dict(_), _) => Ordering::Less,
            (_, Value::Dict(_)) => Ordering::Greater,
            (Value::Func(_), Value::Func(_)) => Ordering::Equal,
            (Value::Func(_), Value::Type(_)) => Ordering::Less,
            (Value::Type(_), Value::Func(_)) => Ordering::Greater,
            (Value::Type(a), Value::Type(b)) => a.cmp(b),
        }
    }
    /// Strict equality comparison.
    /// Returns true if `self` and `other` are of the same type and have the same value.
    pub fn strict_eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Null, Value::Null) => true,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => {
                if a.is_nan() && b.is_nan() {
                    true
                } else if *a == 0.0 && *b == 0.0 {
                    true
                } else {
                    a == b
                }
            },
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::String(a), Value::String(b)) => a == b,
            (Value::List(a), Value::List(b)) => {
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
            (Value::Dict(a), Value::Dict(b)) => {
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
            (Value::Func(a), Value::Func(b)) => Arc::ptr_eq(a, b),
            (Value::Type(a), Value::Type(b)) => a == b,
            _ => false,
        }
    }
    /// Total strict equality comparison. Uses total ordering.
    /// Returns true if `self` and `other` are of the same type and have the same value.
    pub fn total_strict_eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Null, Value::Null) => true,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => {
                if a.is_nan() && b.is_nan() {
                    true
                } else if *a == 0.0 && *b == 0.0 {
                    true
                } else {
                    a.total_cmp(b) == std::cmp::Ordering::Equal
                }
            },
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::String(a), Value::String(b)) => a == b,
            (Value::List(a), Value::List(b)) => {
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
            (Value::Dict(a), Value::Dict(b)) => {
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
            (Value::Func(a), Value::Func(b)) => Arc::ptr_eq(a, b),
            (Value::Type(a), Value::Type(b)) => a == b,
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
    pub fn func(name: &str, func: fn(&[Value], &mut Engine, &Env) -> Result<Value>) -> (Arc<str>, Self) {
        let key: Arc<str> = Arc::from(name);
        (key.clone(), Value::Func(Function::Builtin(key, Arc::new(func)).into()))
    }

    /// Renders the value on several lines, indented with tabs. `idt` is the current depth;
    /// `first_indent` says whether the first line needs indenting (it does not when the value
    /// follows a dictionary key on the same line).
    fn pretty_print_inner(&self, idt: usize, first_indent: bool) -> String {
        let indent = if first_indent { "\t".repeat(idt) } else { String::new() };
        match self {
            Value::Null => format!("{indent}null"),
            Value::Bool(value) => format!("{indent}{value}"),
            Value::Int(value) => format!("{indent}{value}"),
            Value::Float(value) => {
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
            Value::String(value) => format!("{indent}\"{value}\""),
            Value::List(values) => {
                let strings: Vec<String> = values.iter().map(|v| v.pretty_print_inner(idt + 1, true)).collect();
                if strings.is_empty() {
                    format!("{indent}[]")
                } else {
                    format!("{indent}[\n{}\n{indent}]", strings.join(",\n"))
                }
            }
            Value::Dict(values) => {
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
            Value::Func(func) => format!("{indent}{func}"),
            Value::Type(value_type) => format!("{indent}{value_type}"),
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
            Value::Null => "null".to_string(),
            Value::Bool(value) => value.to_string(),
            Value::Int(value) => value.to_string(),
            Value::Float(value) => format!("{:.?}", value),
            Value::String(value) => value.to_string(),
            Value::List(values) => {
                let strings: Vec<String> = values.iter().map(|v| v.display()).collect();
                format!("[{}]", strings.join(", "))
            }
            Value::Dict(values) => {
                let strings: Vec<String> = values.iter().map(|(k, v)| format!("{}: {}", k.0.display(), v.display())).collect();
                format!("{{{}}}", strings.join(", "))
            }
            Value::Func(func) => func.to_string(),
            Value::Type(value_type) => value_type.to_string(),
        }
    }
    /// Renders the value as raw text, using `repr` for arrays and objects (keeping quotes around strings in collections).
    pub fn display_raw(&self) -> String {
        match self {
            Value::List(arr) => {
                let strings: Vec<String> = arr.iter().map(|v| v.repr().to_string()).collect();
                format!("[{}]", strings.join(", "))
            },
            Value::Dict(values) => {
                let strings: Vec<String> = values.iter().map(|(k, v)| format!("{}: {}", k.0.repr().to_string(), v.repr().to_string())).collect();
                format!("{{{}}}", strings.join(", "))
            }
            other => other.display(),
        }
    }
}

/// Wraps text as a string value.
impl From<String> for Value {
    fn from(value: String) -> Self {
        Value::String(value.into())
    }
}
/// Wraps shared text as a string value without copying it.
impl From<Arc<str>> for Value {
    fn from(value: Arc<str>) -> Self {
        Value::String(value)
    }
}
/// Copies text into a string value.
impl From<&str> for Value {
    fn from(value: &str) -> Self {
        Value::String(value.into())
    }
}
/// Wraps an integer.
impl From<i64> for Value {
    fn from(value: i64) -> Self {
        Value::Int(value)
    }
}
/// Wraps a float.
impl From<f64> for Value {
    fn from(value: f64) -> Self {
        Value::Float(value)
    }
}
/// Wraps a boolean.
impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Value::Bool(value)
    }
}
/// Extracts the text of a string value without copying it.
///
/// # Errors
///
/// A type error for any other value; nothing is converted to text implicitly.
impl TryFrom<Value> for Arc<str> {
    type Error = crate::err::Error;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        match value {
            Value::String(s) => Ok(s),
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
impl TryFrom<Value> for String {
    type Error = crate::err::Error;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        match value {
            Value::String(s) => Ok(s.to_string()),
            other => Err(error!(Type,
                "Cannot use {} as a string: a value of type str is required",
                other.diagnostic()
            )),
        }
    }
}
/// Extracts an integer value. Strict: floats, booleans and numeric strings are refused.
/// Use [`EvalValue::to_i64`] for the lenient conversion.
impl TryFrom<Value> for i64 {
    type Error = crate::err::Error;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        match value {
            Value::Int(i) => Ok(i),
            other => Err(error!(Type,
                "Cannot use {} as a strict integer: a value of type int is required",
                other.diagnostic()
            )),
        }
    }
}
/// Extracts a float value. Strict: integers are refused. Use [`EvalValue::to_f64`] for the
/// lenient conversion.
impl TryFrom<Value> for f64 {
    type Error = crate::err::Error;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        match value {
            Value::Float(f) => Ok(f),
            other => Err(error!(Type,
                "Cannot use {} as a strict float: a value of type float is required",
                other.diagnostic()
            )),
        }
    }
}
/// Extracts a boolean value. Strict: other values are refused, even though every value has a
/// truthiness. Use [`EvalValue::truthy`] for that.
impl TryFrom<Value> for bool {
    type Error = crate::err::Error;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        match value {
            Value::Bool(b) => Ok(b),
            other => Err(error!(Type,
                "Cannot use {} as a strict boolean: a value of type bool is required",
                other.diagnostic()
            )),
        }
    }
}
