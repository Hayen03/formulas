//! Custom object types: values whose behaviour the host defines in Rust.
//!
//! A host type implements [`TypeObj`] and is registered with an engine
//! ([`Engine::register`](crate::Engine::register)). Formulas then construct objects by
//! calling the type (`Point(1, 2)`), read their members (`p.x`), call the methods the type
//! registered (`p.norm()`) and apply operators to them (`p + q`).
//!
//! An object serializes as its type path and the properties [`TypeObj::ser`] returns.
//! Deserializing gives an [`UnresolvedObj`], which an engine that registered the type
//! rebuilds with [`TypeObj::resolver`]: evaluation does it as values enter it, and
//! [`Engine::restore_value`](crate::Engine::restore_value) does it on request.

use crate::err::{ObjError, RegistryError};
use std::any::{Any, TypeId};
use std::cmp::Ordering;
use std::fmt::{Debug, Display};
use std::hash::Hash;
use std::sync::Arc;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::{BinaryOperator, Engine, Env, Error, Function, Index, Message, Namespace, NamespaceId, PathDisplay, Result, Type, UnaryOperator, Value, ValueSerializer};

/// The properties of an object, by name: what [`TypeObj::ser`] returns and
/// [`TypeObj::resolver`] receives.
pub type Properties = IndexMap<Arc<str>, Value>;

/// Builds an object from the arguments of a call to its type, `TypeName(args...)`.
pub type Constructor = Arc<dyn Fn(&[Value], &mut Engine, &Env) -> Result<Value> + Send + Sync>;

/// Rebuilds an object from the properties it was serialized with.
pub type Resolver = Arc<dyn Fn(&Properties, &mut Engine) -> Result<Value> + Send + Sync>;

/// The methods of an object type, by name.
pub type Methods = Arc<IndexMap<Arc<str>, Value>>;

/// An object type registered with an engine: its path, how to build and rebuild its objects,
/// and its methods.
pub(crate) struct RegisteredObjType {
    pub path: Namespace,
    pub constructor: Constructor,
    pub resolver: Resolver,
    pub methods: Methods,
    pub static_methods: Methods,
}

impl RegisteredObjType {
    /// Collects the registration of `T`.
    ///
    /// Built-in methods record the type they belong to, so that they serialize as methods of
    /// `T` and resolve among `T`'s methods: a method made with [`Value::func`], which belongs
    /// to no type, is given `T`.
    pub fn new<T: TypeObj>() -> Self {
        let path = T::build_type_path();
        let owner = Type::Obj(path.clone());
        Self {
            constructor: T::constructor(),
            resolver: T::resolver(),
            methods: owned_methods(T::method_registry(), &owner),
            static_methods: owned_methods(T::static_method_registry(), &owner),
            path,
        }
    }

    /// The name of the type: the last segment of its path.
    pub fn name(&self) -> &Arc<str> {
        crate::values::obj_type_name(&self.path)
    }
}

/// Returns `methods` with every built-in that belongs to no type given `owner`.
pub(crate) fn owned_methods(methods: Arc<IndexMap<Arc<str>, Value>>, owner: &Type) -> Arc<IndexMap<Arc<str>, Value>> {
    let orphan = |value: &Value| matches!(value, Value::Func(function) if matches!(function.as_ref(), Function::Builtin { ty: None, .. }));
    if !methods.values().any(orphan) {
        return methods;
    }
    Arc::new(
        methods
            .iter()
            .map(|(name, value)| {
                let value = match value {
                    Value::Func(function) => match function.as_ref() {
                        Function::Builtin { namespace, name, ty: None, func } => Value::Func(Arc::new(Function::Builtin {
                            namespace: namespace.clone(),
                            name: name.clone(),
                            ty: Some(owner.clone()),
                            func: func.clone(),
                        })),
                        _ => value.clone(),
                    },
                    _ => value.clone(),
                };
                (name.clone(), value)
            })
            .collect(),
    )
}

/// The error of an operator a type does not define, which lets the other operand try.
fn unsupported(operator: &'static str, left: Message, right: Option<Message>) -> Error {
    Error::Obj(ObjError::UnsupportedOperation { operator, left, right })
}

/// A Rust type whose values formulas can hold, as [`Value::Obj`].
///
/// # Consistency
///
/// [`total_cmp`](Self::total_cmp) orders the objects of the type, and two objects it finds
/// [`Equal`](Ordering::Equal) are equal for `==` and as dictionary keys. They must then hash
/// alike in [`hash_properties`](Self::hash_properties). An object used as a dictionary key must
/// not change in a way that affects its hash or its equality while it is in the dictionary.
/// Doing so is a logic error: lookups may then miss, or find the wrong entry. It is never
/// undefined behaviour.
///
/// # Operators
///
/// Every operator method has a default that returns [`ObjError::UnsupportedOperation`]. For
/// `a + b` with an object on either side, the engine asks `a`'s type first
/// ([`try_binary_checked`](Self::try_binary_checked)), then, if that is unsupported and `b` is
/// an object of another type, `b`'s type ([`try_binary_checked_r`](Self::try_binary_checked_r)).
/// Any other error stops there. `!=`, `!==` and `not in` ask for `==`, `===` and `in` and negate
/// the answer; `x in obj` asks `obj`'s type, as the right-hand operand. When neither type
/// defines `==` or `===`, two objects are equal when [`total_cmp`](Self::total_cmp) finds them
/// equal.
pub trait TypeObj: Debug + Display + Send + Sync + 'static + Sized {
    /// The name formulas use for this type. It must be a valid identifier and not a reserved
    /// name. By convention it starts with a capital letter (`Point`), so it stands apart from
    /// variables, functions and methods, which are lower case. A binding with the same name
    /// shadows the type.
    ///
    /// Paths identify types across engines and in serialized data. Two Rust types with the
    /// same path stay distinct as values, but their types compare equal, and serialized objects
    /// of either one load as the type registered under that path.
    const NAME: &'static str;
    /// The namespace of the type, outermost segment first: `&["geo"]` for `geo::Point`. Every
    /// segment must be a valid identifier. The default is the root namespace, `&[]`.
    const NAMESPACE: &'static [&'static str] = &[];

    // CONSTRUCTION

    /// Returns the function that builds an object from the arguments of a call to the type:
    /// `Point(3, 4)` calls it with `[3, 4]`. It fails when the arguments are invalid.
    fn constructor() -> Constructor;
    /// Returns the function that rebuilds an object from the properties [`ser`](Self::ser)
    /// returned. It receives the properties already restored, and must depend on them only,
    /// so that rebuilding is deterministic. It fails when the properties are invalid.
    fn resolver() -> Resolver;

    // COMPARISONS

    /// A total order over the objects of this type, consistent with
    /// [`hash_properties`](Self::hash_properties). Used for sorting, for `==` when the type
    /// does not define it, and for dictionary keys.
    ///
    /// Values of different types never reach it: they are ordered by type first.
    fn total_cmp(&self, rhs: &Self) -> Ordering;

    // SERIALIZATION

    /// Returns the properties the object serializes with. [`resolver`](Self::resolver) must
    /// rebuild an equal object from them. Fails for an object that cannot be serialized.
    fn ser(&self) -> Result<Properties>;

    // ARITHMETIC AND LOGIC

    /// Applies the binary operator `op` with this object on the left. The default returns
    /// [`ObjError::UnsupportedOperation`].
    fn try_binary(&self, op: BinaryOperator, rhs: &Value) -> Result<Value> {
        Err(unsupported(op.symbol(), Message::Static(Self::NAME), Some(rhs.type_message())))
    }
    /// Like [`try_binary`](Self::try_binary), for an engine that may forbid allocations or
    /// limit memory: override it to check with the engine
    /// ([`Engine::charge_alloc`](crate::Engine::charge_alloc), ...) before building a large
    /// result. The engine calls this one; the default calls [`try_binary`](Self::try_binary).
    fn try_binary_checked(&self, op: BinaryOperator, rhs: &Value, _eng: &Engine) -> Result<Value> {
        self.try_binary(op, rhs)
    }
    /// Applies the binary operator `op` with this object on the right, `lhs op self`, for a
    /// left-hand operand whose type does not define it. The default returns
    /// [`ObjError::UnsupportedOperation`].
    fn try_binary_r(&self, op: BinaryOperator, lhs: &Value) -> Result<Value> {
        Err(unsupported(op.symbol(), lhs.type_message(), Some(Message::Static(Self::NAME))))
    }
    /// Like [`try_binary_r`](Self::try_binary_r), checking with the engine: see
    /// [`try_binary_checked`](Self::try_binary_checked).
    fn try_binary_checked_r(&self, op: BinaryOperator, lhs: &Value, _eng: &Engine) -> Result<Value> {
        self.try_binary_r(op, lhs)
    }
    /// Applies the unary operator `op` (`-`, `+`, `~`). `not` uses
    /// [`truthy`](Self::truthy) instead. The default returns
    /// [`ObjError::UnsupportedOperation`].
    fn try_unary(&self, op: UnaryOperator) -> Result<Value> {
        Err(unsupported(op.symbol(), Message::Static(Self::NAME), None))
    }
    /// Like [`try_unary`](Self::try_unary), checking with the engine: see
    /// [`try_binary_checked`](Self::try_binary_checked).
    fn try_unary_checked(&self, op: UnaryOperator, _eng: &Engine) -> Result<Value> {
        self.try_unary(op)
    }

    /// Returns the object's truthiness, for `if`, `and`, `or` and `not`. The default fails
    /// with a type error.
    fn truthy(&self) -> Result<bool> {
        Err(Error::Type(Message::Static("This object type does not define truthiness")))
    }

    // ACCESS

    /// Returns `self[key]`. The default fails with [`Error::InvalidOperation`].
    fn index(&self, _key: &Value) -> Result<Value> {
        Err(Error::InvalidOperation(Message::Static("This object type does not support indexing")))
    }
    /// Returns the member `self.member`, such as a property. The default returns
    /// [`LookupError::UnknownMember`](crate::LookupError::UnknownMember)(crate::LookupError::UnknownMember), after which the
    /// engine looks among the methods the type registered: return that error for any member
    /// the object does not hold.
    fn get_member(&self, member: Index) -> Result<Value> {
        Err(Error::Lookup(crate::LookupError::UnknownMember { member, value: Message::Static(Self::NAME) }))
    }
    fn slice(&self, _start: Option<Value>, _end: Option<Value>, _step: Option<Value>) -> Result<Value> {
        Err(Error::InvalidOperation(Message::Static("This object type does not support slicing")))
    }

    // CALLING

    /// Returns `true` when objects of this type can be called, `obj(args)`.
    fn is_callable(&self) -> bool {
        false
    }
    /// Calls the object. The default fails with a type error.
    fn call(&self, _args: &[Value], _eng: &mut Engine, _env: &Env) -> Result<Value> {
        Err(Error::Type(Message::Static("This object type is not callable")))
    }

    // OTHERS
    /// Returns the shared path of the object's type: its namespace, then its name.
    ///
    /// This path should be the one [`build_type_path`](Self::build_type_path) builds, and never
    /// change during the object's lifetime. Build it once and keep it, in a `LazyLock` for
    /// example, so that reading it never allocates.
    fn type_path(&self) -> &Namespace;
    /// Returns a shared str containing the name of the object's type: the last segment of
    /// [`type_path`](Self::type_path).
    fn type_name(&self) -> &Arc<str> {
        crate::values::obj_type_name(self.type_path())
    }
    /// Returns the namespace of the object's type: [`type_path`](Self::type_path) without its
    /// last segment.
    fn namespace(&self) -> &[NamespaceId] {
        let path = self.type_path();
        &path[..path.len() - 1]
    }
    /// Builds the path of the type from [`NAMESPACE`](Self::NAMESPACE) and [`NAME`](Self::NAME).
    /// It allocates.
    fn build_type_path() -> Namespace {
        Self::NAMESPACE.iter().chain(std::iter::once(&Self::NAME)).map(|segment| Arc::from(*segment)).collect()
    }
    /// Returns the instance methods of the type, called as `obj.name(args)` with the object as
    /// their first argument. Built with [`Value::func`]; the registration records the type.
    fn method_registry() -> Arc<IndexMap<Arc<str>, Value>>;
    /// Returns the static methods of the type, called as `TypeName.name(args)` with the type
    /// value as their first argument.
    fn static_method_registry() -> Arc<IndexMap<Arc<str>, Value>>;
    /// Renders the object over several lines, for [`Value::pretty_print`]. `depth` is the
    /// indentation depth; `first_indent` says whether the first line is indented.
    fn pretty_print(&self, _depth: usize, _first_indent: bool) -> String {
        self.display_raw()
    }
    /// Renders the object for an end user, as [`Value::display`] does.
    fn display(&self) -> String;
    /// Renders the object as [`Value::display_raw`] does, for format strings.
    fn display_raw(&self) -> String;
    /// Renders the object close to formula source, as [`Value::repr`] does.
    fn repr(&self) -> Arc<str>;
    /// Converts the object to the built-in type `tp`, as calling the type in a formula does:
    /// `int(obj)`, `str(obj)`. `bool(obj)` uses [`truthy`](Self::truthy) and `type(obj)` gives
    /// the object's type, without calling this. Calling a registered type, `Other(obj)`, calls
    /// its constructor instead. Check with the engine before allocating. Fails for a conversion
    /// the type does not support.
    fn convert(&self, tp: &Type, eng: &Engine) -> Result<Value>;
    /// Hashes the object's properties into `state`, consistently with
    /// [`total_cmp`](Self::total_cmp). The type path is hashed already.
    fn hash_properties(&self, state: &mut dyn std::hash::Hasher);
}

/// The object-safe face of [`TypeObj`], implemented for every `TypeObj`.
pub(crate) trait DynObj: Debug + Display + Send + Sync + Any {
    fn type_path(&self) -> &Namespace;
    fn display_raw(&self) -> String;
    fn repr(&self) -> Arc<str>;
    fn pretty_print(&self, depth: usize, first_indent: bool) -> String;
    fn display(&self) -> String;
    fn total_cmp(&self, other: &dyn DynObj) -> Ordering;
    fn ser(&self) -> Result<Properties>;
    fn try_binary_checked(&self, op: BinaryOperator, rhs: &Value, eng: &Engine) -> Result<Value>;
    fn try_binary_checked_r(&self, op: BinaryOperator, lhs: &Value, eng: &Engine) -> Result<Value>;
    fn try_unary_checked(&self, op: UnaryOperator, eng: &Engine) -> Result<Value>;
    fn truthy(&self) -> Result<bool>;
    fn index(&self, key: &Value) -> Result<Value>;
    fn get_member(&self, member: Index) -> Result<Value>;
    fn slice(&self, start: Option<Value>, end: Option<Value>, step: Option<Value>) -> Result<Value>;
    fn is_callable(&self) -> bool;
    fn call(&self, args: &[Value], eng: &mut Engine, env: &Env) -> Result<Value>;
    fn convert(&self, tp: &Type, eng: &Engine) -> Result<Value>;
    fn dyn_hash(&self, state: &mut dyn std::hash::Hasher);
}

impl<T: TypeObj> DynObj for T {
    fn type_path(&self) -> &Namespace {
        <Self as TypeObj>::type_path(self)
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
    /// Orders by type path, then by Rust type for two types that share a path, then with the
    /// type's own order.
    fn total_cmp(&self, other: &dyn DynObj) -> Ordering {
        // Upcast first: `type_id` must see the object's type, not the reference's.
        let other_any: &dyn Any = other;
        match other_any.downcast_ref::<T>() {
            Some(other) => <Self as TypeObj>::total_cmp(self, other),
            None => <Self as TypeObj>::type_path(self)
                .cmp(other.type_path())
                .then_with(|| TypeId::of::<T>().cmp(&other_any.type_id())),
        }
    }
    fn ser(&self) -> Result<Properties> {
        <Self as TypeObj>::ser(self)
    }
    fn try_binary_checked(&self, op: BinaryOperator, rhs: &Value, eng: &Engine) -> Result<Value> {
        <Self as TypeObj>::try_binary_checked(self, op, rhs, eng)
    }
    fn try_binary_checked_r(&self, op: BinaryOperator, lhs: &Value, eng: &Engine) -> Result<Value> {
        <Self as TypeObj>::try_binary_checked_r(self, op, lhs, eng)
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
    fn slice(&self, start: Option<Value>, end: Option<Value>, step: Option<Value>) -> Result<Value> {
        <Self as TypeObj>::slice(self, start, end, step)
    }
    fn is_callable(&self) -> bool {
        <Self as TypeObj>::is_callable(self)
    }
    fn call(&self, args: &[Value], eng: &mut Engine, env: &Env) -> Result<Value> {
        <Self as TypeObj>::call(self, args, eng, env)
    }
    fn convert(&self, tp: &Type, eng: &Engine) -> Result<Value> {
        <Self as TypeObj>::convert(self, tp, eng)
    }
    fn dyn_hash(&self, state: &mut dyn std::hash::Hasher) {
        self.hash_properties(state);
    }
}

/// A deserialized object not yet rebuilt into its type: its type name and its properties.
///
/// Evaluation rebuilds such objects as they enter it, and
/// [`Engine::restore_value`](crate::Engine::restore_value) on request, with the resolver of
/// the type registered under that name.
///
/// It orders before every resolved object of its type and is never equal to one. Unresolved
/// objects order among themselves by type path, then by their properties sorted by name.
/// Formulas never see this order: the engine restores objects before comparing them.
#[derive(Debug, Clone)]
pub struct UnresolvedObj {
    type_path: Namespace,
    pub(crate) properties: Arc<Properties>,
}

impl UnresolvedObj {
    /// The path of the object's type, as stored.
    pub fn type_path(&self) -> &Namespace {
        &self.type_path
    }

    /// The name of the object's type, as stored: the last segment of its path.
    pub fn type_name(&self) -> &Arc<str> {
        crate::values::obj_type_name(&self.type_path)
    }

    /// The object's properties, as stored.
    pub fn properties(&self) -> &Properties {
        &self.properties
    }

    /// The properties sorted by name. Names are unique, so the order is total.
    fn sorted_properties(&self) -> Vec<(&Arc<str>, &Value)> {
        let mut properties = self.properties.iter().collect::<Vec<_>>();
        properties.sort_by(|(left, _), (right, _)| left.cmp(right));
        properties
    }

    /// Orders by type path, then by properties sorted by name.
    pub fn total_cmp(&self, other: &UnresolvedObj) -> Ordering {
        self.type_path.cmp(&other.type_path).then_with(|| {
            let left = self.sorted_properties();
            let right = other.sorted_properties();
            for ((left_name, left_value), (right_name, right_value)) in left.iter().zip(right.iter()) {
                let order = left_name.cmp(right_name).then_with(|| left_value.total_strict_cmp(right_value));
                if order != Ordering::Equal {
                    return order;
                }
            }
            left.len().cmp(&right.len())
        })
    }

    /// Renders the object over several lines, as [`Value::pretty_print`] does.
    pub fn pretty_print(&self, depth: usize, first_indent: bool) -> String {
        let indent = "\t".repeat(depth);
        let mut parts = Vec::new();
        parts.push(format!("{}<unresolved {}> {{", if first_indent { indent.as_str() } else { "" }, PathDisplay(&self.type_path)));
        for (name, value) in self.properties.iter() {
            parts.push(format!("{indent}\t{name}: {},", value.pretty_print_inner(depth + 1, false)));
        }
        parts.push(format!("{indent}}}"));
        parts.join("\n")
    }

    /// Renders the object as `<unresolved Type> {name: value, ...}`.
    pub fn display(&self) -> String {
        let properties = self
            .properties
            .iter()
            .map(|(name, value)| format!("{name}: {}", value.display()))
            .collect::<Vec<_>>();
        format!("<unresolved {}> {{{}}}", PathDisplay(&self.type_path), properties.join(", "))
    }
}

/// How an [`Obj`] holds its object.
#[derive(Debug, Clone)]
pub(crate) enum ObjInner {
    /// A live object.
    Concrete(Arc<dyn DynObj>),
    /// A deserialized object waiting to be rebuilt.
    Unresolved(Arc<UnresolvedObj>),
}

/// An object value: an instance of a host type ([`TypeObj`]), or a deserialized one not yet
/// rebuilt ([`UnresolvedObj`]). Cloning shares the object.
///
/// ```
/// # use formulas::{Obj, TypeObj};
/// # fn example<Point: TypeObj>(point: Point) -> formulas::Result<()> {
/// let obj = Obj::wrap(point);
/// let point: &Point = obj.cast::<Point>()?;
/// # Ok(()) }
/// ```
#[derive(Debug, Clone)]
pub struct Obj {
    pub(crate) inner: ObjInner,
}

impl Obj {
    /// Wraps an object.
    pub fn wrap<T: TypeObj>(obj: T) -> Self {
        Self {
            inner: ObjInner::Concrete(Arc::new(obj )),
        }
    }

    /// Returns the object as a `T`.
    ///
    /// # Errors
    ///
    /// [`ObjError::MismatchedCast`] when the object has another type, and
    /// [`ObjError::Unresolved`] when it is not yet restored.
    pub fn cast<T: TypeObj>(&self) -> Result<&T> {
        match &self.inner {
            ObjInner::Concrete(concrete) => {
                let any: &dyn Any = &**concrete;
                any.downcast_ref::<T>().ok_or_else(|| {
                    Error::Obj(ObjError::MismatchedCast { expected: T::NAME, found: Message::Shared(crate::values::obj_type_name(concrete.type_path()).clone()) })
                })
            }
            ObjInner::Unresolved(obj) => Err(Error::Obj(ObjError::MismatchedCast {
                expected: T::NAME,
                found: Message::Shared(obj.type_name().clone()),
            })
            .context("The object is not restored yet")),
        }
    }

    /// Returns `false` for a deserialized object not yet rebuilt.
    pub fn is_resolved(&self) -> bool {
        matches!(self.inner, ObjInner::Concrete(_))
    }

    /// Returns the stored form of a deserialized object not yet rebuilt.
    pub fn as_unresolved(&self) -> Option<&UnresolvedObj> {
        match &self.inner {
            ObjInner::Concrete(_) => None,
            ObjInner::Unresolved(obj) => Some(obj),
        }
    }

    /// Address of an unresolved object's shared data, identifying it in the restore cache.
    pub(crate) fn addr(&self) -> Option<usize> {
        match &self.inner {
            ObjInner::Concrete(_) => None,
            ObjInner::Unresolved(obj) => Some(Arc::as_ptr(obj) as *const () as usize),
        }
    }

    /// Returns the name of the object's type.
    pub fn type_name_str(&self) -> &str {
        self.type_name()
    }

    /// Returns the name of the object's type, shared: the last segment of its path.
    pub fn type_name(&self) -> &Arc<str> {
        crate::values::obj_type_name(self.type_path())
    }

    /// Returns the path of the object's type, shared: its namespace, then its name.
    pub fn type_path(&self) -> &Namespace {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.type_path(),
            ObjInner::Unresolved(obj) => &obj.type_path,
        }
    }

    /// Returns the namespace of the object's type.
    pub fn namespace(&self) -> &[NamespaceId] {
        let path = self.type_path();
        &path[..path.len() - 1]
    }

    /// The type name as an error message, without allocating.
    pub(crate) fn type_message(&self) -> Message {
        Message::Shared(self.type_name().clone())
    }

    /// The error of using an object that is not restored yet.
    fn unresolved(&self, operation: &'static str) -> Error {
        Error::Obj(ObjError::Unresolved(Message::Static(operation)))
    }

    /// Renders the object as [`Value::display_raw`] does.
    pub fn display_raw(&self) -> String {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.display_raw(),
            ObjInner::Unresolved(obj) => obj.display(),
        }
    }
    /// Renders the object as [`Value::repr`] does.
    pub fn repr(&self) -> Arc<str> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.repr(),
            ObjInner::Unresolved(obj) => obj.display().into(),
        }
    }
    /// Renders the object as [`Value::pretty_print`] does.
    pub fn pretty_print(&self, depth: usize, first_indent: bool) -> String {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.pretty_print(depth, first_indent),
            ObjInner::Unresolved(obj) => obj.pretty_print(depth, first_indent),
        }
    }
    /// Renders the object as [`Value::display`] does.
    pub fn display(&self) -> String {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.display(),
            ObjInner::Unresolved(obj) => obj.display(),
        }
    }

    /// A total order over objects: by type path, then by Rust type, then with the type's own
    /// order. An unresolved object orders before every resolved one of its type.
    pub fn total_cmp(&self, other: &Self) -> Ordering {
        match (&self.inner, &other.inner) {
            (ObjInner::Concrete(left), ObjInner::Concrete(right)) => left.total_cmp(right.as_ref()),
            (ObjInner::Unresolved(left), ObjInner::Unresolved(right)) => left.total_cmp(right),
            _ => self
                .type_path()
                .cmp(other.type_path())
                .then_with(|| if self.is_resolved() { Ordering::Greater } else { Ordering::Less }),
        }
    }

    /// Applies `self op rhs` with the type's operator: see [`TypeObj::try_binary_checked`].
    pub fn try_binary_checked(&self, op: BinaryOperator, rhs: &Value, eng: &Engine) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.try_binary_checked(op, rhs, eng),
            ObjInner::Unresolved(_) => Err(self.unresolved("an operator was applied to an object not restored yet")),
        }
    }
    /// Applies `lhs op self` with the type's operator: see [`TypeObj::try_binary_checked_r`].
    pub fn try_binary_checked_r(&self, op: BinaryOperator, lhs: &Value, eng: &Engine) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.try_binary_checked_r(op, lhs, eng),
            ObjInner::Unresolved(_) => Err(self.unresolved("an operator was applied to an object not restored yet")),
        }
    }
    /// Applies a unary operator: see [`TypeObj::try_unary_checked`].
    pub fn try_unary_checked(&self, op: UnaryOperator, eng: &Engine) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.try_unary_checked(op, eng),
            ObjInner::Unresolved(_) => Err(self.unresolved("an operator was applied to an object not restored yet")),
        }
    }
    /// Returns the object's truthiness: see [`TypeObj::truthy`].
    pub fn truthy(&self) -> Result<bool> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.truthy(),
            ObjInner::Unresolved(_) => Err(self.unresolved("the truthiness of an object not restored yet was read")),
        }
    }
    /// Returns `self[key]`: see [`TypeObj::index`].
    pub fn index(&self, key: &Value) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.index(key),
            ObjInner::Unresolved(_) => Err(self.unresolved("an object not restored yet was indexed")),
        }
    }
    /// Returns `self.member`: see [`TypeObj::get_member`].
    pub fn get_member(&self, member: Index) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.get_member(member),
            ObjInner::Unresolved(_) => Err(self.unresolved("a member of an object not restored yet was read")),
        }
    }
    /// Returns `self[start:end:step]`: see [`TypeObj::slice`].
    pub fn slice(&self, start: Option<Value>, end: Option<Value>, step: Option<Value>) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.slice(start, end, step),
            ObjInner::Unresolved(_) => Err(self.unresolved("an object not restored yet was sliced")),
        }
    }
    /// Returns `true` when the object can be called: see [`TypeObj::is_callable`].
    pub fn is_callable(&self) -> Result<bool> {
        match &self.inner {
            ObjInner::Concrete(concrete) => Ok(concrete.is_callable()),
            ObjInner::Unresolved(_) => Err(self.unresolved("an object not restored yet was called")),
        }
    }
    /// Calls the object: see [`TypeObj::call`].
    pub fn call(&self, args: &[Value], eng: &mut Engine, env: &Env) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.call(args, eng, env),
            ObjInner::Unresolved(_) => Err(self.unresolved("an object not restored yet was called")),
        }
    }
    /// Converts the object to a built-in type: see [`TypeObj::convert`].
    pub fn convert(&self, tp: &Type, eng: &Engine) -> Result<Value> {
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.convert(tp, eng),
            ObjInner::Unresolved(_) => Err(self.unresolved("an object not restored yet was converted")),
        }
    }
}

/// Hashes the type path, then the properties: the type's own hash for a live object, the
/// stored properties sorted by name for an unresolved one.
impl Hash for Obj {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.type_path().hash(state);
        match &self.inner {
            ObjInner::Concrete(concrete) => concrete.dyn_hash(state),
            ObjInner::Unresolved(obj) => {
                for (name, value) in obj.sorted_properties() {
                    name.hash(state);
                    value.hash(state);
                }
            }
        }
    }
}

/// The object's own `Display`, or `<unresolved Type>`.
impl Display for Obj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            ObjInner::Concrete(concrete) => write!(f, "{}", &concrete),
            ObjInner::Unresolved(obj) => write!(f, "<unresolved {}>", PathDisplay(&obj.type_path)),
        }
    }
}

/// Serde-friendly mirror of an [`Obj`]: its type's namespace and name, and its properties.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjSerializer {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) namespace: Vec<String>,
    pub(crate) name: String,
    pub(crate) properties: IndexMap<String, ValueSerializer>,
}

/// Serializes the object's properties ([`TypeObj::ser`]), or the stored ones of an unresolved
/// object.
impl TryFrom<&Obj> for ObjSerializer {
    type Error = Error;
    fn try_from(obj: &Obj) -> Result<Self> {
        let properties = match &obj.inner {
            ObjInner::Concrete(concrete) => Arc::new(concrete.ser()?),
            ObjInner::Unresolved(obj) => obj.properties.clone(),
        };
        Ok(Self {
            namespace: obj.namespace().iter().map(|segment| segment.to_string()).collect(),
            name: obj.type_name_str().to_owned(),
            properties: properties
                .iter()
                .map(|(name, value)| Ok((name.to_string(), ValueSerializer::try_from(value)?)))
                .collect::<Result<IndexMap<_, _>>>()?,
        })
    }
}

impl TryFrom<Obj> for ObjSerializer {
    type Error = Error;
    fn try_from(obj: Obj) -> Result<Self> {
        Self::try_from(&obj)
    }
}

/// Rebuilds an unresolved object: restoring it needs an engine that registered its type.
impl TryFrom<ObjSerializer> for Obj {
    type Error = Error;
    fn try_from(serializer: ObjSerializer) -> Result<Self> {
        let properties = serializer
            .properties
            .into_iter()
            .map(|(name, value)| Ok((Arc::from(name), Value::try_from(value)?)))
            .collect::<Result<Properties>>()?;
        Ok(Self {
            inner: ObjInner::Unresolved(Arc::new(UnresolvedObj {
                type_path: serializer.namespace.into_iter().chain(std::iter::once(serializer.name)).map(Arc::from).collect(),
                properties: Arc::new(properties),
            })),
        })
    }
}

/// Checks that `name` can name a registered type: an identifier ([`is_identifier`](crate::is_identifier)
/// refuses keywords, literals and built-in type names) other than `args`, which closures bind.
pub(crate) fn check_type_name(name: &str) -> std::result::Result<(), RegistryError> {
    if crate::is_identifier(name) && name != "args" {
        Ok(())
    } else {
        Err(RegistryError::ReservedName(name.into()))
    }
}

/// Checks every segment of a type path with [`check_type_name`]. An empty path names no type.
pub(crate) fn check_type_path(path: &[NamespaceId]) -> std::result::Result<(), RegistryError> {
    if path.is_empty() {
        return Err(RegistryError::ReservedName("".into()));
    }
    path.iter().try_for_each(|segment| check_type_name(segment))
}
