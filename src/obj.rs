use std::cmp::Ordering;
use std::sync::Arc;
use std::fmt::{Debug, Display};
use std::any::Any;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::hash::Hash;

use crate::{BinaryOperator, Engine, Env, Error, Index, Result, Type, UnaryOperator, Value, ValueSerializer};

pub type Properties = IndexMap<Arc<str>, Value>;
pub type Constructor = Arc<dyn Fn(&[Value], &mut Engine, &Env) -> Result<Value>>;
pub type Resolver = Arc<dyn Fn(&IndexMap<Arc<str>, Value>, &Engine) -> Result<Value>>;

/// Represents a registered obj type inside a formula engine.
pub(crate) struct RegisteredObjType {
    pub name: Arc<str>,
    pub constructor: Constructor,
    pub resolver: Resolver,
    pub methods: Arc<IndexMap<Arc<str>, Value>>,
    pub static_methods: Arc<IndexMap<Arc<str>, Value>>,
}

impl RegisteredObjType {
    pub fn new<T: TypeObj>() -> Self {
        Self {
            name: T::NAME.into(),
            constructor: T::constructor(),
            resolver: T::resolver(),
            methods: T::method_registry(),
            static_methods: T::static_method_registry(),
        }
    }
}

/// Trait to be implemented by a custom `Obj` type to be able to be held 
/// within a obj value.
pub trait TypeObj: Debug + Display + Send + Sync + 'static + Sized {
    /// The name formulas use for this type. It must be a valid identifier and not a reserved name. By convention it starts with a capital letter (Point), so it stands apart from variables, functions and methods, which are lower case. A binding with the same name shadows the type.
    const NAME: &'static str;

    // CONSTRUCTION

    /// Construct a new instance of the object from the given arguments.
    /// Used when constructing the object in the formula context.
    /// 
    /// Ex:
    /// ```ignore
    /// let b = B(3, 4) for b.method()
    /// ```
    /// would call B's constructor with the arguments (3, 4).
    /// 
    /// Fails if the arguments are invalid for constructing the object.
    fn constructor() -> Constructor;
    /// Resolve an object's value from its properties after deserialization.
    /// 
    /// The obj should be rebuild using only the provided properties, ie. must be deterministic.
    /// 
    /// The resolver should recursively resolve any nested values as needed.
    /// 
    /// Fails if the properties are invalid for resolving the object.
    fn resolver() -> Resolver;

    // COMPARISONS

    /// Give a total and complete ordering between this object and another of the same type.
    /// This should provide a consistent ordering for all instances of the type.
    /// 
    /// Used for sorting, hashing, and other operations that require a total ordering.
    /// 
    /// In total ordering, values are first ordered by their type, so this only have to compare instances of the same type.
    fn total_cmp(&self, rhs: &Self) -> Ordering;

    // SERIALIZATION
    /// Returns the properties of the object for serialization.
    /// 
    /// Those same properties should be sufficient to reconstruct the object using the resolver.
    /// Should not fail under normal circumstances, but return a `Result` in case of an unserializable value.
    fn ser(&self) -> Result<Properties>;

    // ARITHMETIC AND LOGIC

    /// Attempt to perform a binary operation with another value.
    /// Returns an error if the operation is not supported.
    /// 
    /// Assume the obj is on the left side of the binary operation.
    /// The [`try_binary_r`](Self::try_binary_r) method should be used when the obj is on the right side.
    fn try_binary(&self, op: BinaryOperator, rhs: &Value) -> Result<Value> { Err(Error::Type(format!("Unsupported binary operation {}: {:?} with {:?}", op.symbol(), self.type_name(), rhs.type_name()).into())) }
    /// Like [`try_binary`](Self::try_binary), but must check with the engine for memory and allocation constraints.
    /// 
    /// Fails if must allocate memory or resources and the engine cannot satisfy the request.
    fn try_binary_checked(&self, op: BinaryOperator, rhs: &Value, _eng: &Engine) -> Result<Value> {
        self.try_binary(op, rhs)
    }
    /// Attempt to perform a binary operation with another value.
    /// Returns an error if the operation is not supported.
    /// 
    /// Assume the obj is on the right side of the binary operation.
    /// The [`try_binary`](Self::try_binary) method should be used when the obj is on the left side.
    fn try_binary_r(&self, op: BinaryOperator, lhs: &Value) -> Result<Value> {
        Err(Error::Type(format!("Unsupported binary operation {}: {:?} with {:?}", op.symbol(), lhs.type_name(), self.type_name()).into()))
    }
    /// Like [`try_binary_r`](Self::try_binary_r), but must check with the engine for memory and allocation constraints.
    /// 
    /// Fails if must allocate memory or resources and the engine cannot satisfy the request.
    fn try_binary_checked_r(&self, op: BinaryOperator, lhs: &Value, _eng: &Engine) -> Result<Value> {
        self.try_binary_r(op, lhs)
    }
    /// Attempt to perform a unary operation on this object.
    /// Returns an error if the operation is not supported.
    fn try_unary(&self, op: UnaryOperator) -> Result<Value> { Err(Error::Type(format!("Unsupported unary operation {}: {:?}", op.symbol(), self.type_name()).into())) }
    /// Like [`try_unary`](Self::try_unary), but must check with the engine for memory and allocation constraints.
    /// 
    /// Fails if must allocate memory or resources and the engine cannot satisfy the request.
    fn try_unary_checked(&self, op: UnaryOperator, _eng: &Engine) -> Result<Value> {
        self.try_unary(op)
    }

    /// Attempt to determine the truthiness of this object.
    /// Returns an error if the operation is not supported.
    fn truthy(&self) -> Result<bool> { Err(Error::Type(format!("Cannot determine truthiness of {:?}", self.type_name()).into())) }

    // ACCESS

    /// Attempt to index into this object with the given key (with the `obj[key]` syntax).
    /// 
    /// Fails if the object cannot be indexed with the given key, or if the key is invalid for this object.
    fn index(&self, _key: &Value) -> Result<Value> {
        Err(Error::InvalidOperation { message: format!("Indexing is not supported for type {}", self.type_name()).into() })
    }
    /// Attempt to access a member of this object with the given name (with the `obj.name` syntax).
    /// 
    /// Fails if the object does not have a member with the given name.
    fn get_member(&self, _member: Index) -> Result<Value> {
        Err(Error::InvalidOperation { message: format!("Accessing members is not supported for type {}", self.type_name()).into() })
    }

    // CALLING
    /// Check if this object is callable.
    fn is_callable(&self) -> bool {false}
    /// Attempt to call this object with the given arguments.
    /// Returns an error if the object is not callable.
    fn call(&self, _args: &[Value], _eng: &mut Engine, _env: &Env) -> Result<Value> {
        Err(Error::Type(format!("Object of type {} is not callable", self.type_name()).into()))
    }

    // OTHERS
    fn type_name(&self) -> Arc<str>;
    /// Returns the registry of instance methods for this type.
    fn method_registry() -> Arc<IndexMap<Arc<str>, Value>>;
    /// Returns the registry of static methods for this type.
    fn static_method_registry() -> Arc<IndexMap<Arc<str>, Value>>;
    /// Returns a human-readable representation of this object.
    /// pretty-print usually puts each properties on a different line for better readability.
    /// The `_depth` parameter indicates the current depth of pretty-printing, which can be used to control indentation or recursion depth.
    /// `_first_indent` indicates whether the first line should be indented.
    fn pretty_print(&self, _depth: usize, _first_indent: bool) -> String { self.display_raw() }
    /// Returns a user-friendly representation of this object.
    /// Strings are displayed without quotes, at any depth.
    fn display(&self) -> String;
    fn display_raw(&self) -> String;
    fn repr(&self) -> Arc<str>;
    /// Converts this object to the specified type, as calling the type in a formula does.
    /// Checks if the engine allows the necessary allocations for the conversion before attempting it. Fails if the engine cannot satisfy the allocation request.
    ///
    /// Is used to convert into a preexisting or primitive type.
    /// 
    /// # Errors
    ///
    /// A type error for an unsupported conversion, and the conversion's own errors, such as
    /// [`Error::InvalidInteger`] for `int('abc')`.
    fn convert(&self, tp: &Type, eng: &Engine) -> Result<Value>;
    /// Hash the properties of this object.
    /// Hash the individual properties of this object into the given hasher, not the type's name itself.
    fn hash_properties(&self, state: &mut dyn std::hash::Hasher);

}

/// Internal dyn trait to be implemented by all concrete object types.
pub(crate) trait DynObj: Debug + Display + Send + Sync + Any {

    fn type_name(&self) -> Arc<str>;
    fn display_raw(&self) -> String;
    fn repr(&self) -> Arc<str>;
    fn pretty_print(&self, depth: usize, first_indent: bool) -> String;
    fn display(&self) -> String;
    // fn constructor() -> Arc<dyn Fn(&[Value], &mut Engine, &Env) -> Result<Value>>;
    // fn resolver() -> Arc<dyn Fn(&IndexMap<Arc<str>, Value>, &mut Engine, &Env) -> Result <Value>>;
    fn total_cmp(&self, other: &Obj) -> Ordering;
    fn ser(&self) -> Result<Properties>;
    fn try_binary(&self, op: BinaryOperator, rhs: &Value) -> Result<Value>;
    fn try_binary_checked(&self, op: BinaryOperator, rhs: &Value, eng: &Engine) -> Result<Value>;
    fn try_binary_r(&self, op: BinaryOperator, lhs: &Value) -> Result<Value>;
    fn try_binary_checked_r(&self, op: BinaryOperator, lhs: &Value, eng: &Engine) -> Result<Value>;
    fn try_unary(&self, op: UnaryOperator) -> Result<Value>;
    fn try_unary_checked(&self, op: UnaryOperator, eng: &Engine) -> Result<Value>;
    fn truthy(&self) -> Result<bool>;
    fn index(&self, key: &Value) -> Result<Value>;
    fn get_member(&self, member: Index) -> Result<Value>;
    fn is_callable(&self) -> bool;
    fn call(&self, args: &[Value], eng: &mut Engine, env: &Env) -> Result<Value>;
    fn dyn_hash(&self, state: &mut dyn std::hash::Hasher);

}

impl dyn DynObj {
    pub fn cast<T: TypeObj>(&self) -> Result<&T> {
        if let Some(obj) = (self as &dyn Any).downcast_ref::<T>() {
            Ok(obj)
        } else {
            Err(Error::MismatchedCast("Failed to cast to the requested type".into()))
        }
    }
}

impl<T: TypeObj> DynObj for T {
    fn type_name(&self) -> Arc<str> {
        <Self as TypeObj>::type_name(self)
    }
    fn display_raw(&self) -> String {
        <Self as TypeObj>::display_raw(self)
    }
    fn repr(&self) -> Arc<str> {
        <Self as TypeObj>::repr(self)
    }
    fn pretty_print(&self, depth: usize, first_indent: bool) -> String {
        <Self as TypeObj>::pretty_print(self, depth, first_indent)
    }
    fn display(&self) -> String {
        <Self as TypeObj>::display(self)
    }

    fn total_cmp(&self, other: &Obj) -> Ordering {
        match &other.inner {
            ObjInner::Concrete(o) => {
                match other.cast::<Self>() {
                    Ok(obj) => return self.total_cmp(obj),
                    Err(_) => {
                        let tp_cmp = self.type_name().cmp(&other.type_name());
                        if tp_cmp != Ordering::Equal {
                            return tp_cmp;
                        } else {
                            return self.type_id().cmp(&o.type_id())
                        }
                    },
                }
            },
            ObjInner::Unresolved(_) => return Ordering::Greater,
        }
    }
    fn ser(&self) -> Result<Properties> {
        <Self as TypeObj>::ser(self)
    }
    fn try_binary(&self, op: BinaryOperator, rhs: &Value) -> Result<Value> {
        <Self as TypeObj>::try_binary(self, op, rhs)
    }
    fn try_binary_checked(&self, op: BinaryOperator, rhs: &Value, eng: &Engine) -> Result<Value> {
        <Self as TypeObj>::try_binary_checked(self, op, rhs, eng)
    }
    fn try_binary_r(&self, op: BinaryOperator, lhs: &Value) -> Result<Value> {
        <Self as TypeObj>::try_binary_r(self, op, lhs)
    }
    fn try_binary_checked_r(&self, op: BinaryOperator, lhs: &Value, eng: &Engine) -> Result<Value> {
        <Self as TypeObj>::try_binary_checked_r(self, op, lhs, eng)
    }
    fn try_unary(&self, op: UnaryOperator) -> Result<Value> {
        <Self as TypeObj>::try_unary(self, op)
    }
    fn try_unary_checked(&self, op: UnaryOperator, eng: &Engine) -> Result<Value> {
        <Self as TypeObj>::try_unary_checked(self, op, eng)
    }
    fn truthy(&self) -> Result<bool> {
        <Self as TypeObj>::truthy(self)
    }
    fn index(&self, key: &Value) -> Result<Value> {
        <Self as TypeObj>::index(self, key)
    }
    fn get_member(&self, member: Index) -> Result<Value> {
        <Self as TypeObj>::get_member(self, member)
    }
    fn is_callable(&self) -> bool {
        <Self as TypeObj>::is_callable(self)
    }
    fn call(&self, args: &[Value], eng: &mut Engine, env: &Env) -> Result<Value> {
        <Self as TypeObj>::call(self, args, eng, env)
    }
    fn dyn_hash(&self, state: &mut dyn std::hash::Hasher) {
        self.hash_properties(state);
    }
}

/// Represent an unresolved obj, ie. an deserialized object who could not have yet been rebuilt into a concrete type.
#[derive(Debug, Clone)]
pub struct UnresolvedObj {
    type_name: Arc<str>,
    pub(crate) properties: Arc<Properties>,
}

fn uobj_sort_key((k1, v1): &(&Arc<str>, &Value), (k2, v2): &(&Arc<str>, &Value)) -> Ordering {
    let kcmp = k1.cmp(k2);
    if kcmp != Ordering::Equal {
        kcmp
    } else {
        v1.total_strict_cmp(v2)
    }
}

impl UnresolvedObj {
    pub fn total_cmp(&self, other: &UnresolvedObj) -> Ordering {
        let tp_cmp = self.type_name.cmp(&other.type_name);
        if tp_cmp != Ordering::Equal {
            tp_cmp
        } else {
            let mut pair_self = self.properties.iter().collect::<Vec<_>>();
            let mut pair_other = other.properties.iter().collect::<Vec<_>>();
            pair_self.sort_by(uobj_sort_key);
            pair_other.sort_by(uobj_sort_key);
            for ((k1, v1), (k2, v2)) in pair_self.iter().zip(pair_other.iter()) {
                let cmp = uobj_sort_key(&(k1, v1), &(k2, v2));
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
            pair_self.len().cmp(&pair_other.len())
        }
    }

    pub fn pretty_print(&self, depth: usize, first_indent: bool) -> String {
        let indent = "\t".repeat(depth);
        let mut parts = Vec::new();
        parts.push(format!("{}<Unresolved {}> {{", if first_indent { indent.clone() } else { String::new() }, self.type_name));
        for (k, v) in self.properties.iter() {
            let ppp = v.pretty_print_inner(depth+1, false);
            parts.push(format!("{}{}: {},", indent, k, ppp));
        }
        parts.push(format!("{}}}", indent));
        parts.join("\n")
    }

    pub fn display(&self) -> String {
        let mut builer = format!("<Unresolved {}> {{", self.type_name);
        for (k, v) in self.properties.iter() {
            let ppp = v.display();
            builer.push_str(&format!("{}: {}, ", k, ppp));
        }
        builer.push('}');
        builer
    }
}

/// Internal representation of an object, either concrete or unresolved.
#[derive(Debug, Clone)]
pub(crate) enum ObjInner {
    Concrete(Arc<dyn DynObj>),
    Unresolved(Arc<UnresolvedObj>),
}

/// Public representation of an object, which can be either concrete or unresolved.
/// 
#[derive(Debug, Clone)]
pub struct Obj {
    pub(crate) inner: ObjInner,
}

impl Obj {
    /// Wraps a concrete object into an `Obj`.
    pub fn wrap<T: TypeObj>(obj: T) -> Self {
        Self {
            inner: ObjInner::Concrete(Arc::new(obj)),
        }
    }
    /// Attempts to cast the object to the specified concrete type `T`.
    /// Returns an error if the object is unresolved or if the cast fails.
    pub fn cast<T: TypeObj>(&self) -> Result<&T> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.cast(),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to cast an unresolved object".into())),
        }
    }
    pub fn is_resolved(&self) -> bool {
        match &self.inner {
            ObjInner::Concrete(_) => true,
            ObjInner::Unresolved(_) => false,
        }
    }

    pub fn type_name(&self) -> Arc<str> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.type_name(),
            ObjInner::Unresolved(obj) => obj.type_name.clone(),
        }
    }
    pub fn display_raw(&self) -> String {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.display_raw(),
            ObjInner::Unresolved(obj) => format!("UnresolvedObj({})", obj.type_name),
        }
    }
    pub fn repr(&self) -> Arc<str> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.repr(),
            ObjInner::Unresolved(obj) => Arc::from(format!("UnresolvedObj({})", obj.type_name)),
        }
    }
    pub fn pretty_print(&self, depth: usize, first_indent: bool) -> String {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.pretty_print(depth, first_indent),
            ObjInner::Unresolved(obj) => obj.pretty_print(depth, first_indent),
        }
    }
    pub fn display(&self) -> String {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.display(),
            ObjInner::Unresolved(obj) => obj.display(),
        }
    }

    pub fn total_cmp(&self, other: &Self) -> Ordering {
        match (&self.inner, &other.inner) {
            (ObjInner::Concrete(obj1), ObjInner::Concrete(_)) => obj1.total_cmp(other),
            (ObjInner::Unresolved(a), ObjInner::Unresolved(b)) => a.total_cmp(b),
            (ObjInner::Concrete(_), ObjInner::Unresolved(_)) => Ordering::Greater,
            (ObjInner::Unresolved(_), ObjInner::Concrete(_)) => Ordering::Less,
        }
    }

    pub fn try_binary(&self, op: BinaryOperator, rhs: &Value) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.try_binary(op, rhs),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to perform binary operation on an unresolved object".into())),
        }
    }
    pub fn try_binary_checked(&self, op: BinaryOperator, rhs: &Value, eng: &Engine) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.try_binary_checked(op, rhs, eng),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to perform binary operation on an unresolved object".into())),
        }
    }
    pub fn try_binary_r(&self, op: BinaryOperator, lhs: &Value) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.try_binary_r(op, lhs),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to perform binary operation on an unresolved object".into())),
        }
    }
    pub fn try_binary_checked_r(&self, op: BinaryOperator, lhs: &Value, eng: &Engine) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.try_binary_checked_r(op, lhs, eng),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to perform binary operation on an unresolved object".into())),
        }
    }
    pub fn try_unary(&self, op: UnaryOperator) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.try_unary(op),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to perform unary operation on an unresolved object".into())),
        }
    }
    pub fn try_unary_checked(&self, op: UnaryOperator, eng: &Engine) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.try_unary_checked(op, eng),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to perform unary operation on an unresolved object".into())),
        }
    }
    pub fn truthy(&self) -> Result<bool> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.truthy(),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to check truthiness of an unresolved object".into())),
        }
    }
    pub fn index(&self, key: &Value) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.index(key),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to index an unresolved object".into())),
        }
    }
    pub fn get_member(&self, name: Index) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.get_member(name),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to get member of an unresolved object".into())),
        }
    }
    pub fn is_callable(&self) -> Result<bool> {
        match &self.inner {
            ObjInner::Concrete(obj) => Ok(obj.is_callable()),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to check if an unresolved object is callable".into())),
        }
    }
    pub fn call(&self, args: &[Value], eng: &mut Engine, env: &Env) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(obj) => obj.call(args, eng, env),
            ObjInner::Unresolved(_) => Err(Error::UnresolvedObj("Attempted to call an unresolved object".into())),
        }
    }

}

impl Hash for Obj {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match &self.inner {
            ObjInner::Concrete(obj) => {
                obj.type_name().hash(state);
                obj.dyn_hash(state);
            },
            ObjInner::Unresolved(obj) => {
                obj.type_name.hash(state);
                for (k, v) in obj.properties.iter() {
                    k.hash(state);
                    v.hash(state);
                }
            },
        }
    }
}

impl Display for Obj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            ObjInner::Concrete(obj) => write!(f, "{}", obj),
            ObjInner::Unresolved(obj) => write!(f, "<unresolved {}>", obj.type_name),
        }
    }
}

/// Serializer for an `Obj`, used to convert it into a serializable form.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjSerializer {
    pub(crate) name: String,
    pub(crate) properties: IndexMap<String, ValueSerializer>,
}

impl TryFrom<Obj> for ObjSerializer {
    type Error = Error;
    fn try_from(obj: Obj) -> Result<Self> {
        let (name, props) = match obj.inner {
            ObjInner::Concrete(obj) => {
                let name = obj.type_name().to_string();
                let props = Arc::new(obj.ser()?);
                (name, props)
            },
            ObjInner::Unresolved(obj) => {
                let name = obj.type_name.to_string();
                let props = obj.properties.clone();
                (name, props)
            },
        };
        let properties = props.iter().map(|(k, v)| Ok((k.to_string(), ValueSerializer::try_from(v)?))).collect::<Result<IndexMap<_, _>>>()?;
        Ok(Self { name, properties })
    }
}
impl TryFrom<&Obj> for ObjSerializer {
    type Error = Error;
    fn try_from(obj: &Obj) -> Result<Self> {
        let (name, props) = match &obj.inner {
            ObjInner::Concrete(obj) => {
                let name = obj.type_name().to_string();
                let props = Arc::new(obj.ser()?);
                (name, props)
            },
            ObjInner::Unresolved(obj) => {
                let name = obj.type_name.to_string();
                let props = obj.properties.clone();
                (name, props)
            },
        };
        let properties = props.iter().map(|(k, v)| Ok((k.to_string(), ValueSerializer::try_from(v)?))).collect::<Result<IndexMap<_, _>>>()?;
        Ok(Self { name, properties })
    }
}
impl TryFrom<ObjSerializer> for Obj {
    type Error = Error;
    fn try_from(serializer: ObjSerializer) -> Result<Self> {
        let properties = Arc::new(serializer.properties.into_iter().map(|(k, v)| Ok((Arc::from(k), Value::try_from(v)?))).collect::<Result<IndexMap<_, _>>>()?);
        Ok(Self {
            inner: ObjInner::Unresolved(Arc::new(UnresolvedObj {
                type_name: serializer.name.into(),
                properties,
            })),
        })
    }
}