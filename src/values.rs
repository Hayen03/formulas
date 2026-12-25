use crate::namespace::{Namespace, PathDisplay};
use crate::{err::{ArithmeticError, ConversionError, LimitError}, utils::slice_value};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::sync::Arc;
use serde::de::{Error as DeError};
use std::sync::LazyLock as Lazy;
use std::hash::Hash;

use crate::{Index, builtins, restore::RestoreCache, engine::{CallName, Engine}, env::Env, err::{Error, Result, ResultContext, bail, error}, expr::Expr, func::{BuiltinName, Function, FunctionSerializer}, obj::{Obj, ObjSerializer}, utils::{checked_floor_div_float, checked_floor_div_mod, expect_arity, normalize_index, text_size_bound}};

/// Interned name of the `int` type, shared so type errors need no allocation for it.
pub static INT: Lazy<Arc<str>> = Lazy::new(|| Arc::from("int"));
/// Interned name of the `float` type.
pub static FLOAT: Lazy<Arc<str>> = Lazy::new(|| Arc::from("float"));
/// Interned name of the `bool` type.
pub static BOOL: Lazy<Arc<str>> = Lazy::new(|| Arc::from("bool"));
/// Interned name of the `str` type.
pub static STR: Lazy<Arc<str>> = Lazy::new(|| Arc::from("str"));
/// Interned name of the `char` type.
pub static CHAR: Lazy<Arc<str>> = Lazy::new(|| Arc::from("char"));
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

/// The shared items of a [`List`].
pub type ListInner = Arc<[Value]>;
/// The shared entries of a [`Dict`].
pub type DictInner = Arc<IndexMap<Key, Value>>;

/// The contents of a list value: shared items, and whether one of them is unresolved.
///
/// The flag is computed when the list is built, so [`Value::is_resolved`] is O(1). Read the
/// items through [`Deref`](std::ops::Deref), which gives the shared [`ListInner`].
#[derive(Clone, Debug)]
pub struct List {
    list: ListInner,
    unresolved: bool,
}
impl List {
    /// Wraps shared items, recording whether one of them is unresolved.
    pub fn new(list: ListInner) -> Self {
        let unresolved = list.iter().any(|value| !value.is_resolved());
        Self { list, unresolved }
    }
    /// Wraps shared items whose flag is already known.
    pub(crate) fn with_flag(list: ListInner, unresolved: bool) -> Self {
        Self { list, unresolved }
    }
    /// Returns `false` when one of the items is unresolved (see [`Value::is_resolved`]). O(1).
    pub fn is_resolved(&self) -> bool {
        !self.unresolved
    }
    /// Returns the shared items.
    pub fn into_inner(self) -> ListInner {
        self.list
    }

    /// Returns a mutable reference to the shared items, cloning them if necessary.
    pub fn make_mut(&mut self) -> &mut [Value] {
        Arc::make_mut(&mut self.list)
    }
}
impl std::ops::Deref for List {
    type Target = ListInner;
    fn deref(&self) -> &ListInner {
        &self.list
    }
}
/// Compares the items; the flag follows from them.
impl PartialEq for List {
    fn eq(&self, other: &Self) -> bool {
        self.list == other.list
    }
}
/// Orders the items lexicographically.
impl PartialOrd for List {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.list.partial_cmp(&other.list)
    }
}
impl From<ListInner> for List {
    fn from(list: ListInner) -> Self {
        Self::new(list)
    }
}
impl From<Vec<Value>> for List {
    fn from(list: Vec<Value>) -> Self {
        Self::new(list.into())
    }
}
impl From<&[Value]> for List {
    fn from(list: &[Value]) -> Self {
        Self::new(list.into())
    }
}
impl<const N: usize> From<[Value; N]> for List {
    fn from(list: [Value; N]) -> Self {
        Self::new(Arc::from(list))
    }
}
impl FromIterator<Value> for List {
    fn from_iter<I: IntoIterator<Item = Value>>(iter: I) -> Self {
        Self::new(iter.into_iter().collect())
    }
}
impl From<List> for ListInner {
    fn from(list: List) -> Self {
        list.list
    }
}

/// The contents of a dictionary value: shared entries, and whether one of their keys or
/// values is unresolved.
///
/// The flag is computed when the dictionary is built, so [`Value::is_resolved`] is O(1). Read
/// the entries through [`Deref`](std::ops::Deref), which gives the shared [`DictInner`].
#[derive(Clone, Debug)]
pub struct Dict {
    dict: DictInner,
    unresolved: bool,
}
impl Dict {
    /// Wraps shared entries, recording whether one of their keys or values is unresolved.
    pub fn new(dict: DictInner) -> Self {
        let unresolved = dict.iter().any(|(key, value)| !(key.0.is_resolved() && value.is_resolved()));
        Self { dict, unresolved }
    }
    /// Wraps shared entries whose flag is already known.
    pub(crate) fn with_flag(dict: DictInner, unresolved: bool) -> Self {
        Self { dict, unresolved }
    }
    /// Returns `false` when a key or value is unresolved (see [`Value::is_resolved`]). O(1).
    pub fn is_resolved(&self) -> bool {
        !self.unresolved
    }
    /// Returns the shared entries.
    pub fn into_inner(self) -> DictInner {
        self.dict
    }

    /// Returns a mutable reference to the shared entries, cloning them if necessary.
    pub fn make_mut(&mut self) -> &mut IndexMap<Key, Value> {
        Arc::make_mut(&mut self.dict)
    }
}
impl std::ops::Deref for Dict {
    type Target = DictInner;
    fn deref(&self) -> &DictInner {
        &self.dict
    }
}
/// Compares the entries; the flag follows from them.
impl PartialEq for Dict {
    fn eq(&self, other: &Self) -> bool {
        self.dict == other.dict
    }
}
impl From<DictInner> for Dict {
    fn from(dict: DictInner) -> Self {
        Self::new(dict)
    }
}
impl From<IndexMap<Key, Value>> for Dict {
    fn from(dict: IndexMap<Key, Value>) -> Self {
        Self::new(Arc::new(dict))
    }
}
impl FromIterator<(Key, Value)> for Dict {
    fn from_iter<I: IntoIterator<Item = (Key, Value)>>(iter: I) -> Self {
        Self::new(Arc::new(iter.into_iter().collect()))
    }
}
impl From<Dict> for DictInner {
    fn from(dict: Dict) -> Self {
        dict.dict
    }
}

/// A formula type. Types are values: calling one converts its argument to that type.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Type {
    /// The type of `null`. It prints as `type(null)`, since `null` names the value.
    Null,
    /// `true` and `false`.
    Bool,
    /// 64-bit signed integers.
    Int,
    /// 64-bit IEEE floats, including `inf`, `-inf` and `nan`.
    Float,
    /// Immutable UTF-8 text.
    Str,
    /// Single Unicode characters.
    Char,
    /// Ordered sequences of values.
    List,
    /// Insertion-ordered maps from any value to a value.
    Dict,
    /// Built-in functions and user closures.
    Func,
    /// Type values themselves, so that `type(int) == type`.
    Type,
    /// Custom object types registered in the formula engine, by path: the type's namespace,
    /// then its name.
    Obj(Namespace),
}

impl Type {
    /// Returns the type's name as written in formulas (`"int"`, `"func"`, ...), and `"null"`
    /// for the null type.
    pub fn name(&self) -> &str {
        match self {
            Self::Null => "null",
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Float => "float",
            Self::Str => "str",
            Self::Char => "char",
            Self::List => "list",
            Self::Dict => "dict",
            Self::Func => "func",
            Self::Type => "type",
            Self::Obj(path) => obj_type_name(path),
        }
    }

    /// Returns the type's name as shared text, without allocating: built-in types use interned
    /// names.
    pub fn name_arc(&self) -> Arc<str> {
        match self {
            Self::Null => NULL.clone(),
            Self::Bool => BOOL.clone(),
            Self::Int => INT.clone(),
            Self::Float => FLOAT.clone(),
            Self::Str => STR.clone(),
            Self::Char => CHAR.clone(),
            Self::List => LIST.clone(),
            Self::Dict => DICT.clone(),
            Self::Func => FUNCTION.clone(),
            Self::Type => TYPE.clone(),
            Self::Obj(path) => obj_type_name(path).clone(),
        }
    }

    /// Returns the type named `name` in formulas, or `None`. `null` names the null value,
    /// so it gives `None`.
    /// Custom types name are not recognized and will return `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "bool" => Some(Self::Bool),
            "int" => Some(Self::Int),
            "float" => Some(Self::Float),
            "str" => Some(Self::Str),
            "char" => Some(Self::Char),
            "list" => Some(Self::List),
            "dict" => Some(Self::Dict),
            "func" => Some(Self::Func),
            "type" => Some(Self::Type),
            "null" => None,
            _ => None,
        }
    }

    /// Converts `value` to this type, as calling the type in a formula does.
    /// Checks if the engine allows the necessary allocations for the conversion before attempting it. Fails if the engine cannot satisfy the allocation request.
    ///
    /// # Errors
    ///
    /// A type error for an unsupported conversion, and the conversion's own errors, such as
    /// [`ConversionError::InvalidInteger`](crate::ConversionError::InvalidInteger) for `int('abc')`.
    pub fn convert(&self, value: &Value, eng: &Engine) -> Result<Value> {
        self.check_alloc(value, eng)?;
        match (self, value) {
            (Self::Type, _) => Ok(Value::Type(value.value_type())),
            (Self::Bool, _) => Ok(Value::Bool(value.truthy()?)),
            (Self::Obj(path), Value::Obj(obj)) if obj.type_path() == path => Ok(value.clone()),
            (_, Value::Obj(obj)) => obj.convert(self, eng),
            (Self::Int, Value::Char(character)) => Ok(Value::Int(*character as i64)),
            (Self::Str, Value::Char(character)) => Ok(Value::String(character.to_string().into())),
            (Self::Char, Value::Char(_)) => Ok(value.clone()),
            (Self::Char, Value::Int(code)) => u32::try_from(*code)
                .ok()
                .and_then(char::from_u32)
                .map(Value::Char)
                .ok_or_else(|| Error::Conversion(ConversionError::InvalidChar { value: value.diagnostic_message() })),
            (Self::Char, Value::String(text)) => {
                let mut characters = text.chars();
                match (characters.next(), characters.next()) {
                    (Some(character), None) => Ok(Value::Char(character)),
                    _ => Err(Error::Conversion(ConversionError::InvalidChar { value: value.diagnostic_message() })),
                }
            }
            (Self::Int, _) => Ok(Value::Int(value.to_i64()?)),
            (Self::Float, _) => Ok(Value::Float(value.to_f64()?)),
            (Self::Str, _) => Ok(Value::String(value.to_string().into())),
            (Self::Null, Value::Null)
            | (Self::List, Value::List(_))
            | (Self::Dict, Value::Dict(_))
            | (Self::Func, Value::Func(_)) => Ok(value.clone()),
            (Self::List, Value::String(text)) => Ok(Value::List(List::with_flag(
                text.chars().map(Value::Char).collect(),
                false,
            ))),
            (Self::List, Value::Dict(entries)) => Ok(Value::List(List::with_flag(
                entries.keys().cloned().map(|key| key.0).collect(),
                entries.unresolved,
            ))),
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
                Ok(Value::Dict(Dict::with_flag(Arc::new(result), entries.unresolved)))
            }
            _ => bail!(Type, "Cannot convert {} to {}", value.diagnostic(), self.name()),
        }
    }

    /// Refuses converting `value` to this type when that allocates and the engine forbids it.
    fn check_alloc(&self, value: &Value, engine: &Engine) -> Result<()> {
        match (self, value) {
            (Self::Str, _) if !engine.allow_alloc => Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to convert to a str when allocation are not allowed")))),
            (Self::List, Value::String(_)) if !engine.allow_alloc => Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to convert a str to a list when allocation are not allowed")))),
            (Self::List, Value::Dict(_)) if !engine.allow_alloc => Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to convert a dict to a list when allocation are not allowed")))),
            (Self::Dict, Value::List(_)) if !engine.allow_alloc => Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to convert a list to a dict when allocation are not allowed")))),
            _ => Ok(()),
        }
    }

    /// Returns the method registry for this type, if it has one.
    /// Returns `None` for types that do not have a method registry, such as object types (as they should register theirs with the engine).
    pub fn method_registry(&self) -> Option<&IndexMap<Arc<str>, Value>> {
        use crate::builtins;
        match self {
            Self::Bool => Some(&builtins::BOOL_METHODS),
            Self::Null => Some(&builtins::NULL_METHODS),
            Self::Str => Some(&builtins::STR_METHODS),
            Self::Char => Some(&builtins::CHAR_METHODS),
            Self::List => Some(&builtins::LIST_METHODS),
            Self::Dict => Some(&builtins::DICT_METHODS),
            Self::Float => Some(&builtins::FLOAT_METHODS),
            Self::Int => Some(&builtins::INT_METHODS),
            Self::Func => Some(&builtins::FUNC_METHODS),
            Self::Type => Some(&builtins::TYPE_METHODS),
            Self::Obj(_) => None,
        }
    }

    pub fn static_method_registry(&self) -> Option<&IndexMap<Arc<str>, Value>> {
        use crate::builtins;
        match self {
            Self::Bool => Some(&builtins::T_BOOL_METHODS),
            Self::Null => Some(&builtins::T_NULL_METHODS),
            Self::Str => Some(&builtins::T_STR_METHODS),
            Self::Char => Some(&builtins::T_CHAR_METHODS),
            Self::List => Some(&builtins::T_LIST_METHODS),
            Self::Dict => Some(&builtins::T_DICT_METHODS),
            Self::Float => Some(&builtins::T_FLOAT_METHODS),
            Self::Int => Some(&builtins::T_INT_METHODS),
            Self::Func => Some(&builtins::T_FUNC_METHODS),
            Self::Type => Some(&builtins::T_TYPE_METHODS),
            Self::Obj(_) => None,
        }
    }

}


/// Writes the type as formula source: its name, except the null type, which is written
/// `type(null)` so that a formatted AST does not turn it into the null *value*.
/// The name of an object type: the last segment of its path.
pub(crate) fn obj_type_name(path: &Namespace) -> &Arc<str> {
    path.last().expect("a type path ends with the type's name")
}

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Keep the null type distinct from the null value in formatted ASTs.
        if *self == Self::Null {
            f.write_str("type(null)")
        } else if let Self::Obj(path) = self {
            write!(f, "{}", PathDisplay(path))
        } else {
            f.write_str(self.name())
        }
    }
}

/// A [`Value`] used as a dictionary key.
///
/// Keys compare with [`Value::total_strict_eq`]: `1`, `1.0` and `true` are three keys, NaN
/// equals NaN, and `0.0` equals `-0.0`. Hashing agrees with that equality.
#[derive(Debug, Clone)]
pub struct Key(pub Value);
/// Hashes the value consistently with [`Key`]'s equality: all NaNs hash alike, and so do
/// `0.0` and `-0.0`.
impl Hash for Key {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

/// Strict equality ([`Value::total_strict_eq`]): `1`, `1.0` and `true` are three keys;
/// NaN equals NaN.
impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_strict_eq(&other.0)
    }
}
impl Eq for Key {}
impl Value {
    /// Feeds the value into `state` for use as a dictionary key.
    ///
    /// Each variant writes a distinct tag byte first, so values of different types hash apart.
    /// NaNs and signed zeros are normalized to match [`total_strict_eq`](Self::total_strict_eq).
    /// Dictionaries hash their entries in sorted key order, so two dictionaries with the same
    /// entries hash alike in any insertion order. Functions hash by identity, the address of
    /// their shared allocation.
    pub fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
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
            Value::Obj(obj) => {
                state.write_u8(9);
                obj.hash(state);
            }
            Value::Char(c) => {
                state.write_u8(10);
                c.hash(state);
            }
        }
    }
}

/// Writes the key as formula source ([`Value::repr`]), so string keys appear quoted.
impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.repr())
    }
}

/// Builds a key from anything that converts into a [`Value`], e.g. `Key::from("name")`.
impl<T> From<T> for Key where Value: From<T> {
    fn from(value: T) -> Self {
        Key(Value::from(value))
    }
}

/// Compares an integer and a float exactly, over the whole range of both types.
/// Returns `true` when `text` holds exactly the character `c`.
pub(crate) fn is_single_char(text: &str, c: char) -> bool {
    let mut chars = text.chars();
    chars.next() == Some(c) && chars.next().is_none()
}

/// Compares the character `c`, as the string holding only it, with `text`.
fn cmp_char_str(c: char, text: &str) -> Ordering {
    let mut buffer = [0; 4];
    let single: &str = c.encode_utf8(&mut buffer);
    single.cmp(text)
}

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

/// A formula value.
///
/// Strings, lists, dictionaries and functions are reference-counted, so cloning a value is
/// cheap. Every value is immutable: operations that "modify" a collection build a new one.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Value {
    /// The absence of a value. Falsy.
    Null,
    /// A boolean. In arithmetic and comparisons it counts as `0` or `1`.
    Bool(bool),
    /// A 64-bit signed integer. Arithmetic is checked and fails with [`ArithmeticError::Overflow`](crate::ArithmeticError::Overflow).
    Int(i64),
    /// A 64-bit float. Compares exactly against integers.
    Float(f64),
    /// Immutable text, shared: cloning the value shares the characters.
    String(Arc<str>),
    /// A single Unicode character, written `c'a'`. Indexing or iterating a string gives its characters.
    Char(char),
    /// An immutable list. Operations that "modify" a list build a new one.
    List(List),
    /// An immutable dictionary that remembers insertion order.
    Dict(Dict),
    /// A callable: a built-in or a user closure.
    Func(Arc<Function>),
    /// A type value such as `int`, which converts its argument when called.
    Type(Type),
    /// A user-defined object instance.
    Obj(Obj),
}
/// Formula equality (`==`): numbers compare by value across `int`, `float` and `bool`
/// (so `1 == 1.0 == true`), a character equals the string holding only it (`c'a' == "a"`),
/// NaN differs from itself, lists and dictionaries compare element
/// by element, and functions compare by definition. Values of other mixed types differ.
///
/// For the stricter equality of dictionary keys, see [`Value::total_strict_eq`].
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
            (Value::Char(a), Value::Char(b)) => a == b,
            (Value::Char(a), Value::String(b)) | (Value::String(b), Value::Char(a)) => is_single_char(b, *a),
            (Value::List(a), Value::List(b)) => a == b,
            (Value::Dict(a), Value::Dict(b)) => a == b,
            (Value::Obj(a), Value::Obj(b)) => a.total_cmp(b) == Ordering::Equal,
            (Value::Func(a), Value::Func(b)) => a == b,
            (Value::Type(a), Value::Type(b)) => a == b,
            _ => false,
        }
    }
}
/// Formula ordering (`<`, `<=`, ...): numbers, booleans included, compare by value,
/// strings and characters by Unicode scalar values (a character as the string holding only it), lists lexicographically, `null` equals `null`, and
/// types in declaration order. Dictionaries, functions and mixed types give `None`, which
/// the comparison operators report as a type error. For a total order, see
/// [`Value::total_cmp`].
impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => a.partial_cmp(b),
            (Value::Float(a), Value::Float(b)) => a.partial_cmp(b),
            (Value::Int(a), Value::Float(b)) => cmp_int_float(*a, *b).into(),
            (Value::Float(a), Value::Int(b)) => cmp_int_float(*b, *a).reverse().into(),
            (Value::String(a), Value::String(b)) => a.partial_cmp(b),
            (Value::Char(a), Value::Char(b)) => a.partial_cmp(b),
            (Value::Char(a), Value::String(b)) => Some(cmp_char_str(*a, b)),
            (Value::String(a), Value::Char(b)) => Some(cmp_char_str(*b, a).reverse()),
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
/// Compares a value with an integer from host code, e.g. `value > 3`. Numbers and
/// booleans compare; other values give `None`.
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
/// Mirror of `PartialOrd<i64> for Value`, with the integer on the left.
impl PartialOrd<Value> for i64 {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        other.partial_cmp(self).map(|o| o.reverse())
    }
}
/// Mirror of `PartialEq<i64> for Value`.
impl PartialEq<Value> for i64 {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}
/// `value == 3` from host code. Numbers compare by value; a boolean equals every integer
/// with the same truthiness, so `Value::Bool(true) == 5` holds here, while in a formula
/// only `1` equals `true`.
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
/// Compares a value with a float from host code, e.g. `value < 0.5`.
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
/// `value == 0.5` from host code. Numbers compare by value; a boolean equals every float
/// with the same truthiness, so `true` equals `2.5`, as formula `==` does not.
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
/// Mirror of `PartialOrd<f64> for Value`.
impl PartialOrd<Value> for f64 {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        other.partial_cmp(self).map(|o| o.reverse())
    }
}
/// Mirror of `PartialEq<f64> for Value`.
impl PartialEq<Value> for f64 {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}
/// Compares a value with a boolean from host code. Numbers compare by truthiness
/// (`false < true`), so `5` equals `true`. Other values give `None`.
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
/// `value == true` from host code. Numbers compare by truthiness, so every nonzero number
/// equals `true`; in a formula, only `1` equals `true`.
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
/// Mirror of `PartialOrd<bool> for Value`.
impl PartialOrd<Value> for bool {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        other.partial_cmp(self).map(|o| o.reverse())
    }
}
/// Mirror of `PartialEq<bool> for Value`.
impl PartialEq<Value> for bool {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}
/// Compares a string value with a `&str` from host code; other values give `None`.
impl PartialOrd<str> for Value {
    fn partial_cmp(&self, other: &str) -> Option<Ordering> {
        match self {
            Value::String(a) => (**a).partial_cmp(other),
            _ => None,
        }
    }
}
/// `value == *"text"` from host code; only a string value can be equal.
impl PartialEq<str> for Value {
    fn eq(&self, other: &str) -> bool {
        match self {
            Value::String(a) => **a == *other,
            _ => false,
        }
    }
}
/// Mirror of `PartialOrd<str> for Value`.
impl PartialOrd<Value> for str {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        other.partial_cmp(self).map(|o| o.reverse())
    }
}
/// Mirror of `PartialEq<str> for Value`.
impl PartialEq<Value> for str {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}
/// A readable rendering close to formula syntax: strings in double quotes and characters as
/// `c'a'`, unescaped;
/// floats with a decimal point (`2.0`); `inf`, `-inf` and `nan` by name; lists as `[a, b]`
/// and dictionaries as `{"key": value}`.
///
/// For escaped strings, use [`Value::repr`]; for user-facing text without quotes, use
/// [`Value::display`]. For a round trip, use serde.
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
            Value::Char(value) => write!(f, "c'{}'", value),
            Value::List(values) => {
                let strings: Vec<String> = values.iter().map(|v| v.to_string()).collect();
                write!(f, "[{}]", strings.join(", "))
            }
            Value::Dict(values) => {
                let strings: Vec<String> = values
                    .iter()
                    .map(|(k, v)| format!("\"{}\": {}", k.0, v))
                    .collect();
                write!(f, "{{{}}}", strings.join(", "))
            }
            Value::Func(func) => write!(f, "{func}"),
            Value::Type(value_type) => write!(f, "{value_type}"),
            Value::Obj(obj) => write!(f, "{obj}"),
        }
    }
}

/// Formats call arguments for an error message, keeping their values and types.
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

/// Renders an expression compactly, for call-stack context in errors.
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
/// Deserializes through [`ValueSerializer`], then rebuilds the value. A built-in
/// becomes a [`Function::Deferred`] holding its name, resolved when it is first called.
impl<'de> Deserialize<'de> for Value {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let deser = ValueSerializer::deserialize(deserializer)?;
        Self::try_from(deser).map_err(<D as serde::Deserializer<'de>>::Error::custom)
    }
}
/// Serializes through [`ValueSerializer`], which represents non-finite floats
/// explicitly and stores built-ins by name, so every value round-trips with any serde
/// format.
impl Serialize for Value {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        ValueSerializer::try_from(self).map_err(|err| serde::ser::Error::custom(err))?.serialize(serializer)
    }
}

/// Serde-friendly mirror of [`Value`].
///
/// Runtime values share data through `Arc`, may use any value as a dictionary key (which
/// formats like JSON reject), hold built-in functions as Rust pointers, and include `NaN`
/// and infinities (which JSON lacks). Here, dictionaries become lists of [`DictSerializer`]
/// pairs, non-finite floats have their own variants, and built-ins are stored by name.
///
/// It also implements a total order and hashing, so serialized values can be compared or
/// deduplicated as they are.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ValueSerializer {
    Null,
    Bool(bool),
    Int(i64),
    /// A finite float. Non-finite floats use `Nan`, `PosInf` or `NegInf` instead.
    Float(f64),
    /// A float NaN, which formats like JSON represent as no number.
    Nan,
    /// Positive float infinity.
    PosInf,
    /// Negative float infinity.
    NegInf,
    String(String),
    Char(char),
    List(Box<[ValueSerializer]>),
    /// A dictionary as an ordered list of key/value pairs, so non-string keys survive formats
    /// whose maps take string keys only.
    Dict(Box<[DictSerializer]>),
    /// A function: either a closure with its captures, or a built-in by name.
    Func(Box<FunctionSerializer>),
    Type(Type),
    Obj(ObjSerializer),
}
/// Converts a runtime value, splitting non-finite floats into their own variants and
/// replacing built-in function pointers by their names. This copies the whole value.
impl TryFrom<&Value> for ValueSerializer {
    type Error = Error;
    fn try_from(value: &Value) -> Result<Self> {
        Ok(match value {
            Value::Null => ValueSerializer::Null,
            Value::Bool(b) => ValueSerializer::Bool(*b),
            Value::Int(i) => ValueSerializer::Int(*i),
            Value::Float(f) => {
                if f.is_nan() {
                    return Ok(ValueSerializer::Nan);
                }
                if f.is_infinite() {
                    if f.is_sign_positive() {
                        return Ok(ValueSerializer::PosInf);
                    } else {
                        return Ok(ValueSerializer::NegInf);
                    }
                }
                ValueSerializer::Float(*f)
            },
            Value::String(s) => ValueSerializer::String(s.to_string()),
            Value::Char(c) => ValueSerializer::Char(*c),
            Value::List(arr) => {
                let serialized_arr: Box<[ValueSerializer]> =
                    arr.iter().map(ValueSerializer::try_from).collect::<Result<Box<[ValueSerializer]>>>()?;
                ValueSerializer::List(serialized_arr)
            }
            Value::Dict(obj) => {
                let serialized_obj: Box<[DictSerializer]> =
                    obj.iter()
                        .map(|(k, v)| Ok(DictSerializer { key: ValueSerializer::try_from(&k.0)?, value: ValueSerializer::try_from(v)? }))
                        .collect::<Result<Vec<DictSerializer>>>()?.into();
                ValueSerializer::Dict(serialized_obj)
            }
            Value::Func(func) => ValueSerializer::Func(Box::new(FunctionSerializer::try_from(func.as_ref())?)),
            Value::Type(value_type) => ValueSerializer::Type(value_type.clone()),
            Value::Obj(obj) => ValueSerializer::Obj(obj.try_into()?),
        })
    }
}
/// Rebuilds a runtime value. Built-ins become [`Function::Deferred`] values holding their
/// names.
///
/// # Errors
///
/// Fails when a serialized closure body is not a valid expression.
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
            ValueSerializer::Char(c) => Value::Char(c),
            ValueSerializer::List(arr) => {
                let deserialized_arr: List =
                    arr.into_vec().into_iter().map(Value::try_from).collect::<Result<Vec<Value>, crate::err::Error>>()?.into();
                Value::List(deserialized_arr)
            }
            ValueSerializer::Dict(obj) => {
                let deserialized_obj: Dict =
                    obj.into_iter()
                        .map(|DictSerializer { key, value }| Ok((Key(Value::try_from(key)?), Value::try_from(value)?)))
                        .collect::<Result<IndexMap<Key, Value>, crate::err::Error>>()?.into();
                Value::Dict(deserialized_obj)
            }
            ValueSerializer::Func(func) => {
                let func = Function::try_from(*func)?;
                Value::Func(Arc::new(func))
            }
            ValueSerializer::Obj(obj) => {
                Value::Obj(Obj::try_from(obj)?)
            }
        })
    }
}

/// One dictionary entry of a [`ValueSerializer::Dict`].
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
            ValueSerializer::List(value) => {
                state.write_u8(9);
                for item in value {
                    item.hash(state);
                }
            }
            ValueSerializer::Dict(value) => {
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
            ValueSerializer::Char(value) => {
                state.write_u8(13);
                value.hash(state);
            }
            ValueSerializer::Obj(obj) => {
                state.write_u8(12);
                obj.name.hash(state);
                // Sorted, like the order: equal objects hash alike.
                let mut properties: Vec<_> = obj.properties.iter().collect();
                properties.sort();
                properties.hash(state);
            }
        }
    }
}
/// A total order over serialized values, used to sort and deduplicate them.
///
/// Values of different kinds are ordered by kind:
/// `null < bool < -inf < finite floats < +inf < nan < int < str < char < list < dict < func < type < obj`.
/// Within a kind: numbers by value, strings lexicographically, lists first by length and
/// then element by element, dictionaries by their sorted entries. All functions are equal.
/// Objects are compared by their name first, then by their properties in sorted order.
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
            (Self::Char(a), Self::Char(b)) => a.cmp(b),
            (Self::PosInf, Self::PosInf) => Ordering::Equal,
            (Self::NegInf, Self::NegInf) => Ordering::Equal,
            (Self::Nan, Self::Nan) => Ordering::Equal,
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Null, Self::Null) => Ordering::Equal,
            (Self::List(a), Self::List(b)) => {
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
            (Self::Dict(a), Self::Dict(b)) => {
                let mut entries_a: Vec<_> = a.iter().collect();
                let mut entries_b: Vec<_> = b.iter().collect();
                entries_a.sort();
                entries_b.sort();
                entries_a.cmp(&entries_b)
            },
            (Self::Obj(a), Self::Obj(b)) => {
                let name_cmp = a.name.cmp(&b.name);
                if name_cmp != Ordering::Equal {
                    return name_cmp;
                }
                let mut entries_a: Vec<_> = a.properties.iter().collect();
                let mut entries_b: Vec<_> = b.properties.iter().collect();
                entries_a.sort();
                entries_b.sort();
                return entries_a.cmp(&entries_b);
            },
            (Self::Obj(_), _) => Ordering::Greater,
            (_, Self::Obj(_)) => Ordering::Less,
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
            (Self::Char(_), _) => Ordering::Less,
            (_, Self::Char(_)) => Ordering::Greater,
            (Self::List(_), _) => Ordering::Less,
            (_, Self::List(_)) => Ordering::Greater,
            (Self::Dict(_), _) => Ordering::Less,
            (_, Self::Dict(_)) => Ordering::Greater,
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

    /// Returns the value's truthiness: `null`, `false`, `0`, `0.0`, and empty strings, lists
    /// and dictionaries are falsy; everything else, NaN and every character included, is truthy.
    pub fn truthy(&self) -> Result<bool> {
        Ok(match self {
            Self::Null => false,
            Self::Bool(value) => *value,
            Self::Int(value) => *value != 0,
            Self::Float(value) => *value != 0.0,
            Self::String(value) => !value.is_empty(),
            Self::Char(_) => true,
            Self::List(value) => !value.is_empty(),
            Self::Dict(value) => !value.is_empty(),
            Self::Func(_) | Self::Type(_) => true,
            Self::Obj(obj) => obj.truthy()?,
        })
    }

    /// Describes the value for an error message: its rendering, escaped and capped at 180
    /// characters, followed by its type.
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
    /// [`diagnostic`](Self::diagnostic) as a message, or an empty one when the evaluation
    /// forbids allocations.
    pub(crate) fn diagnostic_message(&self) -> crate::err::Message {
        if crate::err::alloc_forbidden() {
            crate::err::Message::Static("")
        } else {
            crate::err::Message::Owned(self.diagnostic())
        }
    }

    /// Converts integers, floats, booleans and numeric strings to `i64`. Floats are
    /// truncated, with Rust's `as` semantics.
    ///
    /// # Errors
    ///
    /// A type error for other values, and [`ConversionError::InvalidInteger`](crate::ConversionError::InvalidInteger) for a non-numeric string.
    pub fn to_i64(&self) -> Result<i64> {
        match self {
            Self::Int(value) => Ok(*value),
            Self::Float(value) => Ok(*value as i64),
            Self::Bool(value) => Ok(if *value { 1 } else { 0 }),
            Self::String(value) => value.parse::<i64>().map_err(|source| {
                Error::Conversion(ConversionError::InvalidInteger { value: self.diagnostic_message(), source })
            }),
            _ => bail!(Type,
                "Cannot convert {} to an integer: only int, float, bool, and numeric strings are accepted",
                self.diagnostic()
            ),
        }
    }
    /// Converts integers, floats, booleans and numeric strings to `f64`.
    ///
    /// # Errors
    ///
    /// A type error for other values, and [`ConversionError::InvalidFloat`](crate::ConversionError::InvalidFloat) for a non-numeric string.
    pub fn to_f64(&self) -> Result<f64> {
        match self {
            Self::Int(value) => Ok(*value as f64),
            Self::Float(value) => Ok(*value),
            Self::Bool(value) => Ok(if *value { 1.0 } else { 0.0 }),
            Self::String(value) => value.parse::<f64>().map_err(|source| {
                Error::Conversion(ConversionError::InvalidFloat { value: self.diagnostic_message(), source })
            }),
            _ => bail!(Type,
                "Cannot convert {} to a number: only int, float, bool, and numeric strings are accepted",
                self.diagnostic()
            ),
        }
    }

    /// Renders the value close to formula source: strings double-quoted and escaped, characters
    /// as `c'a'`, escaped, floats
    /// with a decimal point, `inf`, `-inf` and `nan` by name, collections with their elements in
    /// `repr` form.
    ///
    /// It is meant for reading: some values, such as functions or floats written with an
    /// exponent, parse back differently or fail to parse. For a round trip, use serde.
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
            Self::Char(value) => format!("c{:?}", value).into(),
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
            Self::Obj(obj) => obj.repr(),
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

    /// Describes the value's type for an error message, without allocating: built-in types
    /// use interned names, and objects their type's name.
    pub(crate) fn type_message(&self) -> crate::err::Message {
        match self {
            Self::Obj(obj) => obj.type_message(),
            other => crate::err::Message::Shared(other.type_name()),
        }
    }

    /// Returns the name of the value's type, as written in formulas.
    pub fn type_name(&self) -> Arc<str> {
        match self {
            Self::Null => NULL.clone(),
            Self::Bool(_) => BOOL.clone(),
            Self::Int(_) => INT.clone(),
            Self::Float(_) => FLOAT.clone(),
            Self::String(_) => STR.clone(),
            Self::Char(_) => CHAR.clone(),
            Self::List(_) => LIST.clone(),
            Self::Dict(_) => DICT.clone(),
            Self::Func(_) => FUNCTION.clone(),
            Self::Type(_) => TYPE.clone(),
            Self::Obj(obj) => obj.type_name().clone(),
        }
    }

    /// Returns the value's type, as `type(value)` does in formulas.
    pub fn value_type(&self) -> Type {
        match self {
            Self::Null => Type::Null,
            Self::Bool(_) => Type::Bool,
            Self::Int(_) => Type::Int,
            Self::Float(_) => Type::Float,
            Self::String(_) => Type::Str,
            Self::Char(_) => Type::Char,
            Self::List(_) => Type::List,
            Self::Dict(_) => Type::Dict,
            Self::Func(_) => Type::Func,
            Self::Type(_) => Type::Type,
            Self::Obj(obj) => Type::Obj(obj.type_path().clone())
        }
    }

    /// Returns `true` for values that can be called with `value(...)`: functions, types, and
    /// objects whose type makes them callable.
    pub fn is_callable(&self) -> bool {
        match self {
            Self::Func(_) | Self::Type(_) => true,
            Self::Obj(obj) => obj.is_callable().unwrap_or(false),
            _ => false,
        }
    }

    /// Returns the methods of the value's type, or `None` for a type without methods.
    pub fn method_registry(&self) -> Option<&'static IndexMap<Arc<str>, Value>> {
        match self {
            Self::List(_) => Some(&*builtins::LIST_METHODS),
            Self::Dict(_) => Some(&*builtins::DICT_METHODS),
            Self::String(_) => Some(&*builtins::STR_METHODS),
            Self::Char(_) => Some(&*builtins::CHAR_METHODS),
            Self::Int(_) => Some(&*builtins::INT_METHODS),
            Self::Float(_) => Some(&*builtins::FLOAT_METHODS),
            Self::Type(t) => {
                builtins::T_METHODS.get(t).map(|reg| &**reg)
            },
            _ => None,
        }
    }

    /// Applies the indexing operation, like `value[member]` in formulas: a dictionary by
    /// key, a list or string by position (negative positions count from the end), an object
    /// as its type defines ([`TypeObj::index`](crate::TypeObj::index)).
    ///
    /// # Errors
    ///
    /// [`LookupError::UnknownKey`](crate::LookupError::UnknownKey) or [`LookupError::IndexOutOfBounds`](crate::LookupError::IndexOutOfBounds) for a missing entry,
    /// and [`Error::InvalidOperation`] for a value that cannot be indexed.
    pub fn index(&self, member: &Value) -> Result<Value> {
        match (self, member) {
            (Self::Dict(map), key) => map.get(&Key(key.clone())).cloned().ok_or_else(|| Error::unknown_key(key)),
            (Self::List(list), Self::Int(index)) => Ok(list[normalize_index(*index, list.len())?].clone()),
            // ASCII text has one byte per character, which saves counting them.
            (Self::String(text), Self::Int(index)) if text.is_ascii() => {
                Ok(Self::Char(text.as_bytes()[normalize_index(*index, text.len())?] as char))
            }
            (Self::String(text), Self::Int(index)) => {
                let length = text.chars().count();
                let index = normalize_index(*index, length)?;
                Ok(Self::Char(text.chars().nth(index).expect("normalize_index checks the bounds")))
            }
            (Self::Obj(obj), key) => obj.index(key),
            _ => bail!(InvalidOperation, "Cannot index {} with {}", self.diagnostic(), member.diagnostic()),
        }
    }

    /// Retrieves a member of the value, like `value.member` in formulas: a dictionary entry
    /// (string or integer key), a list or string element by position, an object's own member,
    /// or else a method of the value's type.
    ///
    /// The methods an object type registers with an engine are found by the engine, not here.
    ///
    /// # Errors
    ///
    /// [`LookupError::UnknownMember`](crate::LookupError::UnknownMember) when the value has no such member, and
    /// [`LookupError::IndexOutOfBounds`](crate::LookupError::IndexOutOfBounds) for a position outside a list or string.
    pub fn get_member(&self, member: &Index) -> Result<Value> {
        let method = |name: &Arc<str>| self.method_registry().and_then(|registry| registry.get(name)).cloned();
        match (self, member) {
            (Self::Dict(map), Index::String(name)) => map
                .get(&Key(Value::String(name.clone())))
                .cloned()
                .or_else(|| method(name))
                .ok_or_else(|| Error::unknown_member(member, self)),
            (Self::Dict(map), Index::Int(index)) => map
                .get(&Key(Value::Int(*index)))
                .cloned()
                .ok_or_else(|| Error::unknown_member(member, self)),
            (Self::List(_) | Self::String(_), Index::Int(index)) => self.index(&Value::Int(*index)),
            (Self::Obj(obj), _) => obj.get_member(member.clone()),
            (_, Index::String(name)) => method(name).ok_or_else(|| Error::unknown_member(member, self)),
            (_, Index::Int(_)) => Err(Error::unknown_member(member, self)),
        }
    }

    /// Returns a sliced version of the value, according to the given start, end, and step.
    ///
    /// For lists, this returns a new list containing the elements in the specified range.
    /// For strings, this returns a new string containing the characters in the specified range.
    ///
    /// # Errors
    ///
    /// [`Error::forbidden_allocation`](crate::Error::forbidden_allocation) if allocation is forbidden and slicing would require it.
    /// 
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) if slicing with incorrect values.
    pub fn slice(&self, start: Option<Value>, end: Option<Value>, step: Option<Value>) -> Result<Value> {
        match self {
            Self::List(_) | Self::String(_) => {
                let start = start.map(|v| if let Value::Int(i) = v {Ok(i)} else { Err(Error::InvalidOperation("Start must be an integer".into())) }).transpose()?;
                let end = end.map(|v| if let Value::Int(i) = v {Ok(i)} else { Err(Error::InvalidOperation("End must be an integer".into())) }).transpose()?;
                let step = step.map(|v| if let Value::Int(i) = v {Ok(i)} else { Err(Error::InvalidOperation("Step must be an integer".into())) }).transpose()?;
                slice_value(self, start, end, step.unwrap_or(1))
            },
            Self::Obj(obj) => obj.slice(start, end, step),
            _ => Err(Error::InvalidOperation("Cannot slice this value".into())),
        }
    }

    /// Calls the value as a function.
    ///
    /// - A user-defined function binds its leading arguments to its parameters, accepts extra
    ///   ones, and binds the complete list to `args`. Its captured values come first in
    ///   lookup, then the caller's environment.
    /// - A built-in type converts its single argument; a registered object type calls its
    ///   constructor.
    /// - An object is called if its type makes it callable ([`TypeObj::call`](crate::TypeObj::call)).
    ///
    /// What a host built-in, constructor or object returns is restored when it is unresolved,
    /// so formulas only see resolved values.
    ///
    /// # Errors
    ///
    /// Fails when the value is not callable, when arguments are missing, when the call-depth
    /// limit is reached, or when the function itself fails.
    pub fn call(
        self,
        arguments: &[Value],
        formula: &mut Engine,
        env: &Env,
    ) -> Result<Value> {
        match self {
            Self::Type(Type::Obj(type_path)) => formula.construct(&type_path, arguments, env),
            Self::Type(value_type) => formula.with_call_frame(CallName::Named { namespace: crate::root(), name: value_type.name_arc(), ty: None }, |formula| {
                expect_arity(value_type.name(), arguments, 1)?;
                value_type.check_alloc(&arguments[0], formula)?;
                match (&value_type, &arguments[0]) {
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
                value_type.convert(&arguments[0], formula)
            }).with_context(|| format!("Conversion to `{value_type}` failed with {}", diagnostic_arguments(arguments))),
            Self::Func(function) => match function.as_ref() {
                Function::Builtin { namespace, name, func, ty } => {
                    let result = formula
                        .with_call_frame(CallName::Named { namespace: namespace.clone(), name: name.clone(), ty: ty.clone() }, |formula| func(arguments, formula, env))
                        .with_context(|| {
                            format!(
                                "Call to builtin `{}` failed with {}",
                                BuiltinName(namespace, ty.as_ref(), name),
                                diagnostic_arguments(arguments)
                            )
                        })?;
                    formula.restore_cached(&result, &mut RestoreCache::default())
                },
                Function::Deferred { namespace, name, ty } => {
                    let func = formula.find_builtin(namespace, ty.as_ref(), name)?;
                    Value::Func(Arc::new(Function::Builtin { namespace: namespace.clone(), name: name.clone(), ty: ty.clone(), func }))
                        .call(arguments, formula, env)
                },
                Function::User(closure) => formula.call_closure(closure, arguments, env, &mut RestoreCache::default()),
            },
            Self::Obj(obj) if obj.is_callable()? => {
                let name = CallName::Type(obj.type_path().clone());
                let result = formula
                    .with_call_frame(name, |formula| obj.call(arguments, formula, env))
                    .with_context(|| format!("Call to an object of type `{}` failed with {}", obj.type_name(), diagnostic_arguments(arguments)))?;
                formula.restore_cached(&result, &mut RestoreCache::default())
            }
            value => bail!(Type,
                "Cannot call {}: this value is not callable",
                value.diagnostic()
            ),
        }
    }

    /// Returns `false` when the value is, or holds at any depth, something deserialization left
    /// to resolve: an object of a registered type ([`Obj`] before restoring) or a built-in
    /// stored by name ([`Function::Deferred`]).
    ///
    /// Lists, dictionaries and closures record this when they are built, so the check
    /// looks at the value's surface only: O(1), except for a closure, which checks each of its
    /// captures' flags. Restore unresolved values with
    /// [`Engine::restore_value`](crate::Engine::restore_value); evaluation restores them on
    /// its own as they enter it.
    pub fn is_resolved(&self) -> bool {
        match self {
            Self::List(list) => list.is_resolved(),
            Self::Dict(dict) => dict.is_resolved(),
            Self::Obj(obj) => obj.is_resolved(),
            Self::Func(function) => function.is_resolved(),
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::Float(_) | Self::String(_) | Self::Char(_) | Self::Type(_) => true,
        }
    }

    /// Returns the text of a string, or of a character written into `buffer`, so that both
    /// can be read as `&str` without allocating. Other values give `None`.
    pub(crate) fn as_text<'a>(&'a self, buffer: &'a mut [u8; 4]) -> Option<&'a str> {
        match self {
            Self::String(text) => Some(text),
            Self::Char(character) => Some(character.encode_utf8(buffer)),
            _ => None,
        }
    }

    /// Builds a list value, recording whether one of its items is unresolved.
    pub fn list(list: List) -> Self {
        Self::List(list)
    }

    /// Builds a dictionary value, recording whether one of its keys or values is unresolved.
    pub fn dict(dict: Dict) -> Self {
        Self::Dict(dict)
    }

    /// Address of the shared contents of an unresolved list, dictionary, function or object,
    /// identifying it in the restore cache. `None` for values that are never unresolved.
    pub(crate) fn restore_addr(&self) -> Option<usize> {
        match self {
            Self::List(list) => Some(Arc::as_ptr(list) as *const () as usize),
            Self::Dict(dict) => Some(Arc::as_ptr(dict) as *const () as usize),
            Self::Func(function) => Some(Arc::as_ptr(function) as *const () as usize),
            Self::Obj(obj) => obj.addr(),
            _ => None,
        }
    }

    /// Formula `+`.
    ///
    /// - Two integers add with overflow checking; an integer and a float give a float.
    /// - A bool counts as an integer (`true` is `1`, `false` is `0`).
    /// - Two strings, or two lists, concatenate. Characters concatenate with characters and
    ///   strings into a string (`c'a' + c'b' == "ab"`).
    /// - Two dictionaries merge: right-hand entries win, and keep the position of the
    ///   left-hand key they replace.
    ///
    /// Text conversion is always explicit, so `"a" + 1` is a type error.
    ///
    /// # Errors
    ///
    /// A type error for any other pair of operands; [`ArithmeticError::Overflow`](crate::ArithmeticError::Overflow) when integers overflow.
    pub fn try_add(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Ok(Self::Int(a.checked_add(*b).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Integer addition overflow".into())))?)),
            (Self::Int(a), Self::Bool(b)) => {
                let b = if *b {1} else {0};
                Ok(Self::Int(a.checked_add(b).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Integer addition overflow".into())))?))
            },
            (Self::Bool(a), Self::Int(b)) => {
                let a: i64 = if *a {1} else {0};
                Ok(Self::Int(a.checked_add(*b).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Integer addition overflow".into())))?))
            },
            (Self::Bool(a), Self::Bool(b)) => {
                let a = if *a {1} else {0};
                let b = if *b {1} else {0};
                Ok(Self::Int(a + b))
            },
            (Self::Float(a), Self::Float(b)) => Ok(Self::Float(a + b)),
            (Self::Int(a), Self::Float(b)) => Ok(Self::Float((*a as f64) + b)),
            (Self::Float(a), Self::Int(b)) => Ok(Self::Float(a + (*b as f64))),
            (Self::String(a), Self::String(b)) => Ok(Self::String(format!("{a}{b}").into())),
            (Self::String(_) | Self::Char(_), Self::String(_) | Self::Char(_)) => {
                let (mut left, mut right) = ([0; 4], [0; 4]);
                let (Some(a), Some(b)) = (self.as_text(&mut left), other.as_text(&mut right)) else {
                    unreachable!("strings and characters are text")
                };
                Ok(Self::String(format!("{a}{b}").into()))
            }
            (Self::List(a), Self::List(b)) => {
                Ok(Self::list(a.iter().chain(b.iter()).cloned().collect()))
            }
            (Self::Dict(a), Self::Dict(b)) => {
                let mut merged = DictInner::clone(a);
                Arc::make_mut(&mut merged).extend(b.iter().map(|(key, value)| (key.clone(), value.clone())));
                Ok(Self::Dict(Dict::with_flag(merged, a.unresolved || b.unresolved)))
            }
            _ => bail!(Type,
                "Cannot add {} and {}: both values must be compatible numbers, two strings, two lists, or two dictionaries",
                self.diagnostic(),
                other.diagnostic()
            ),
        }
    }
    /// Like [`try_add`](Self::try_add), refusing concatenations of strings, lists and
    /// dictionaries when the engine forbids allocations.
    pub fn checked_try_add(&self, other: &Self, engine: &Engine) -> Result<Self> {
        match (self, other) {
            (Self::List(_), Self::List(_)) if !engine.allow_alloc => Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to concatenate lists when allocations are not allowed")))),
            (Self::String(_) | Self::Char(_), Self::String(_) | Self::Char(_)) if !engine.allow_alloc => Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to concatenate strs when allocations are not allowed")))),
            (Self::Dict(_), Self::Dict(_)) if !engine.allow_alloc => Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to concatenate dicts when allocations are not allowed")))),
            _ => self.try_add(other),
        }
    }
    /// Formula `-` on numbers. Two integers subtract with overflow checking; a float makes
    /// the result a float.
    ///
    /// # Errors
    ///
    /// A type error unless both operands are integers or floats (booleans are refused);
    /// [`ArithmeticError::Overflow`](crate::ArithmeticError::Overflow) when integers overflow.
    pub fn try_sub(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Ok(Self::Int(a.checked_sub(*b).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Integer subtraction overflow".into())))?)),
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
    /// - Numbers multiply as for [`try_add`](Self::try_add): checked for integers, a float as
    ///   soon as one side is a float.
    /// - A bool counts as an integer (`true` is `1`, `false` is `0`).
    /// - A string and an integer, in either order, repeat the string (`"ab" * 3 == "ababab"`).
    ///   A character repeats into a string (`c'a' * 3 == "aaa"`).
    ///
    /// From a formula, the size of a repeated string is checked against the memory limit before
    /// this runs; a direct call from Rust skips that check.
    ///
    /// # Errors
    ///
    /// A type error for other operands, [`Error::InvalidArgument`] for a negative repetition
    /// count, and [`ArithmeticError::Overflow`](crate::ArithmeticError::Overflow) when integers overflow.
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
            (Self::Int(a), Self::Int(b)) => Ok(Self::Int(a.checked_mul(*b).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Integer multiplication overflow".into())))?)),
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
            (Self::Char(character), Self::Int(b))
            | (Self::Int(b), Self::Char(character)) => {
                if *b < 0 {
                    bail!(InvalidArgument,
                        "Cannot multiply {} by {}: a string repetition count cannot be negative",
                        self.diagnostic(),
                        other.diagnostic()
                    );
                }
                Ok(Self::String(std::iter::repeat_n(*character, *b as usize).collect::<String>().into()))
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
                    Ok(Self::list(arr.iter().cloned().cycle().take(arr.len() * (*b as usize)).collect()))
                }
            },
            _ => bail!(Type,
                "Cannot multiply {} and {}: both values must be numeric, or one must be a string and the other an integer",
                self.diagnostic(),
                other.diagnostic()
            ),
        }
    }
    /// Like [`try_mul`](Self::try_mul), refusing string repetition when the engine forbids
    /// allocations.
    pub fn checked_try_mul(&self, other: &Self, engine: &Engine) -> Result<Self> {
        match (self, other) {
            (Self::String(_), Self::Int(count)) if *count != 1 && !engine.allow_alloc => {Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to repeat a str when allocations are not allowed"))))},
            (Self::Int(count), Self::String(_)) if *count != 1 && !engine.allow_alloc => {Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to repeat a str when allocations are not allowed"))))},
            (Self::Char(_), Self::Int(_)) | (Self::Int(_), Self::Char(_)) if !engine.allow_alloc => {Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to repeat a char when allocations are not allowed"))))},
            (Self::List(_), Self::Int(count)) if *count != 1 && !engine.allow_alloc => {Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to repeat a list when allocations are not allowed"))))},
            (Self::Int(count), Self::List(_)) if *count != 1 && !engine.allow_alloc => {Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to repeat a list when allocations are not allowed"))))},
            _ => self.try_mul(other),
        }
    }
    /// Formula `/`: true division. The result is a float, even for two integers
    /// (`7 / 2 == 3.5`). For integer division, use [`try_floor_div`](Self::try_floor_div).
    ///
    /// # Errors
    ///
    /// A type error unless both operands are integers or floats; [`ArithmeticError::DivisionByZero`](crate::ArithmeticError::DivisionByZero) for a
    /// zero divisor (`0` or `0.0`).
    pub fn try_div(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                Ok(Self::Float((*a as f64) / (*b as f64)))
            }
            (Self::Float(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                Ok(Self::Float(a / b))
            }
            (Self::Int(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                Ok(Self::Float((*a as f64) / b))
            }
            (Self::Float(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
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
    /// Formula `%`: the remainder of a division, with the sign of the *divisor*, as in
    /// Python (`-7.0 % 2.0 == 1.0`).
    ///
    /// # Errors
    ///
    /// A type error unless both operands are integers or floats; [`ArithmeticError::DivisionByZero`](crate::ArithmeticError::DivisionByZero) for a
    /// zero divisor; [`ArithmeticError::Overflow`](crate::ArithmeticError::Overflow) for `i64::MIN % -1`.
    pub fn try_mod(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot compute {} modulo {}: modulo by zero", self.diagnostic(), other.diagnostic());
                }
                let (_q, r) = checked_floor_div_mod(*a, *b)?;
                Ok(Self::Int(r))
            }
            (Self::Float(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot compute {} modulo {}: modulo by zero", self.diagnostic(), other.diagnostic());
                }
                let (_q, r) = checked_floor_div_float(*a, *b)?;
                Ok(Self::Float(r))
            }
            (Self::Int(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot compute {} modulo {}: modulo by zero", self.diagnostic(), other.diagnostic());
                }
                let a = *a as f64;
                let b = *b;
                let (_q, r) = checked_floor_div_float(a, b)?;
                Ok(Self::Float(r))
            }
            (Self::Float(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot compute {} modulo {}: modulo by zero", self.diagnostic(), other.diagnostic());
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
    /// Formula `//`: division rounded towards negative infinity, as in Python
    /// (`-7 // 2 == -4`). Two integers give an integer; a float gives a float.
    ///
    /// # Errors
    ///
    /// A type error unless both operands are integers or floats; [`ArithmeticError::DivisionByZero`](crate::ArithmeticError::DivisionByZero) for a
    /// zero divisor; [`ArithmeticError::Overflow`](crate::ArithmeticError::Overflow) for `i64::MIN // -1`.
    pub fn try_floor_div(&self, other: &Self) -> Result<Self> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot floor-divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                let (q, _r) = checked_floor_div_mod(*a, *b)?;
                Ok(Self::Int(q))
            }
            (Self::Float(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot floor-divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                let (q, _r) = checked_floor_div_float(*a, *b)?;
                Ok(Self::Float(q))
            }
            (Self::Int(a), Self::Float(b)) => {
                if *b == 0.0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot floor-divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
                }
                let (q, _r) = checked_floor_div_float(*a as f64, *b)?;
                Ok(Self::Float(q))
            }
            (Self::Float(a), Self::Int(b)) => {
                if *b == 0 {
                    bail!(ArithmeticError::DivisionByZero, "Cannot floor-divide {} by {}: division by zero", self.diagnostic(), other.diagnostic());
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

    /// A total order over values, used for sorting.
    ///
    /// Numbers and booleans compare by value with each other. Other values of different types
    /// order by type: `null < numbers < text < list < dict < func < type < obj`. Within a type:
    /// text lexicographically, a character as the string holding only it, lists first by length then element by element, dictionaries
    /// by their entries in sorted key order, types in declaration order, objects by type name
    /// then with their type's [`total_cmp`](crate::TypeObj::total_cmp). NaN equals NaN, `0.0`
    /// equals `-0.0`, and all functions are equal.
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
            (Value::Int(a), Value::Float(b)) => cmp_int_float(*a, *b),
            (Value::Float(a), Value::Int(b)) => cmp_int_float(*b, *a).reverse(),
            (Value::String(a), Value::String(b)) => a.cmp(b),
            (Value::Char(a), Value::Char(b)) => a.cmp(b),
            (Value::Char(a), Value::String(b)) => cmp_char_str(*a, b),
            (Value::String(a), Value::Char(b)) => cmp_char_str(*b, a).reverse(),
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
            (Value::Obj(a), Value::Obj(b)) => a.total_cmp(b),
            (Value::Obj(_), _) => Ordering::Greater,
            (_, Value::Obj(_)) => Ordering::Less,
            (Value::Null, _) => Ordering::Less,
            (_, Value::Null) => Ordering::Greater,
            (Value::Int(_), _) => Ordering::Less,
            (_, Value::Int(_)) => Ordering::Greater,
            (Value::Bool(_), _) => Ordering::Less,
            (_, Value::Bool(_)) => Ordering::Greater,
            (Value::Float(_), _) => Ordering::Less,
            (_, Value::Float(_)) => Ordering::Greater,
            (Value::String(_) | Value::Char(_), _) => Ordering::Less,
            (_, Value::String(_) | Value::Char(_)) => Ordering::Greater,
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
    /// A total order like [`total_cmp`](Self::total_cmp), keeping types apart: every value
    /// of one type orders before every value of the next, in the order
    /// `null < bool < float < int < str < char < list < dict < func < type < obj`. Objects order by
    /// type name, then with their type's [`total_cmp`](crate::TypeObj::total_cmp).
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
            (Value::Char(a), Value::Char(b)) => a.cmp(b),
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
            (Value::Obj(a), Value::Obj(b)) => a.total_cmp(b),
            (Value::Obj(_), _) => Ordering::Greater,
            (_, Value::Obj(_)) => Ordering::Less,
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
            (Value::Char(_), _) => Ordering::Less,
            (_, Value::Char(_)) => Ordering::Greater,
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
    /// Strict equality, `===`: the same type and the same value. NaN equals NaN, `0.0`
    /// equals `-0.0`, and functions are equal when they are the same function object.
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
            (Value::Char(a), Value::Char(b)) => a == b,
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
            (Value::Obj(a), Value::Obj(b)) => a.total_cmp(b) == Ordering::Equal,
            (Value::Func(a), Value::Func(b)) => Arc::ptr_eq(a, b),
            (Value::Type(a), Value::Type(b)) => a == b,
            _ => false,
        }
    }
    /// Strict equality as dictionary keys use it ([`Key`]): like
    /// [`strict_eq`](Self::strict_eq), with dictionaries compared by their entries in sorted key
    /// order.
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
            (Value::Char(a), Value::Char(b)) => a == b,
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
                for ((key_a, value_a), (key_b, value_b)) in sorted_a.into_iter().zip(sorted_b) {
                    if key_a != key_b || !value_a.total_strict_eq(value_b) {
                        return false;
                    }
                }
                true
            },
            (Value::Obj(a), Value::Obj(b)) => a.total_cmp(b) == Ordering::Equal,
            (Value::Func(a), Value::Func(b)) => Arc::ptr_eq(a, b),
            (Value::Type(a), Value::Type(b)) => a == b,
            _ => false,
        }
    }

    /// Wraps a Rust function as a named built-in, returning `(name, value)` ready to insert
    /// into an environment or method registry.
    ///
    /// ```
    /// # use formulas::{Env, Value, Engine, Result};
    /// fn double(arguments: &[Value], _: &mut Engine, _: &Env) -> Result<Value> {
    ///     arguments[0].try_mul(&Value::Int(2))
    /// }
    /// let (name, value) = Value::func("double", double);
    /// assert_eq!(name.as_ref(), "double");
    /// assert!(value.is_callable());
    /// ```
    pub fn func(name: &str, func: impl Fn(&[Value], &mut Engine, &Env) -> Result<Value> + 'static + Send + Sync) -> (Arc<str>, Self) {
        let key: Arc<str> = Arc::from(name);
        (key.clone(), Value::Func(Function::Builtin { namespace: crate::root(), ty: None, name: key, func: Arc::new(func) }.into()))
    }

    /// Renders the value on several lines, indented with tabs. `idt` is the current depth;
    /// `first_indent` says whether the first line needs indenting (it does not when the value
    /// follows a dictionary key on the same line).
    pub fn pretty_print_inner(&self, idt: usize, first_indent: bool) -> String {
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
            Value::Char(value) => format!("{indent}c'{value}'"),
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
                    .map(|(k, v)| format!("{indentp1}{}: {}", k.0.pretty_print_inner(idt+1, false), v.pretty_print_inner(idt+1, false)))
                    .collect();
                if strings.is_empty() {
                    format!("{indent}{{}}")
                } else {
                    format!("{indent}{{\n{}\n{indent}}}", strings.join(",\n"))
                }
            }
            Value::Func(func) => format!("{indent}{func}"),
            Value::Type(value_type) => format!("{indent}{value_type}"),
            Value::Obj(obj) => obj.pretty_print(idt, first_indent),
        }
    }
    /// Renders the value over several lines, with each list element and dictionary entry on
    /// its own line, indented with tabs. Scalars render as in [`Display`](std::fmt::Display).
    /// Meant for debugging and logs.
    pub fn pretty_print(&self) -> String {
        self.pretty_print_inner(0, true)
    }
    /// Renders the value as text for an end user: strings and characters without quotes, at any depth.
    pub fn display(&self) -> String {
        match self {
            Value::Null => "null".to_string(),
            Value::Bool(value) => value.to_string(),
            Value::Int(value) => value.to_string(),
            Value::Float(value) => format!("{:.?}", value),
            Value::String(value) => value.to_string(),
            Value::Char(value) => value.to_string(),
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
            Value::Obj(obj) => obj.display(),
        }
    }
    /// Renders the value as text, with collections in [`repr`](Self::repr) form, so strings
    /// inside a list or dictionary keep their quotes. Backs `list.fmt`.
    pub fn display_raw(&self) -> String {
        match self {
            Value::List(arr) => {
                let strings: Vec<String> = arr.iter().map(|v| v.repr().to_string()).collect();
                format!("[{}]", strings.join(", "))
            },
            Value::Dict(values) => {
                let strings: Vec<String> = values.iter().map(|(k, v)| format!("{}: {}", k.0.repr(), v.repr())).collect();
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
/// A type error for any other value.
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
/// A type error for any other value.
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
/// For the lenient conversion, use [`Value::to_i64`].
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
/// Extracts a float value. Strict: integers are refused. For the lenient conversion, use
/// [`Value::to_f64`].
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
/// Extracts a boolean value. Strict: other values are refused. For truthiness, use
/// [`Value::truthy`].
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
