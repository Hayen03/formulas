//! Python classes as formula types.
//!
//! An instance of a registered class enters formulas as a [`PyObj`]: operators call the
//! class's dunder methods, members are its public attributes, and calling the type in a
//! formula calls the class.

use std::{cmp::Ordering, fmt, hash::Hasher, sync::{Arc, Mutex}};

use formulas::{BinaryOperator, Constructor, Engine, Env, Error, Index, LookupError, Message, Namespace, ObjError, PathDisplay, Properties, Resolver, Result, Type, TypeObj, UnaryOperator, Value};
use indexmap::IndexMap;
use pyo3::{prelude::*, types::{PyDict, PyTuple, PyType}};

use crate::{errors::from_py_err, values::{ev_to_py, py_to_ev, wrap_callable}};

/// The registered classes, with the path formulas use for them. Shared by every engine, so an
/// instance converts the same way whichever engine receives it.
static CLASSES: Mutex<Vec<(Py<PyType>, Namespace)>> = Mutex::new(Vec::new());

/// Returns the formula path of the class of `value`, when that exact class is registered.
pub fn registered_path(value: &Bound<'_, PyAny>) -> Option<Namespace> {
    let class = value.get_type();
    CLASSES.lock().unwrap()
        .iter()
        .find(|(registered, _)| registered.bind(value.py()).is(&class))
        .map(|(_, path)| path.clone())
}

/// Remembers `class` under `path`, replacing an earlier path of the same class.
pub fn remember(class: &Bound<'_, PyType>, path: Namespace) {
    let mut classes = CLASSES.lock().unwrap();
    classes.retain(|(registered, _)| !registered.bind(class.py()).is(class));
    classes.push((class.clone().unbind(), path));
}

/// Builds what the engine needs to register `class` under `path`: its constructor, its
/// resolver and its static methods (the public classmethods and staticmethods).
pub fn class_type(py: Python<'_>, class: &Bound<'_, PyType>, path: &Namespace) -> PyResult<(Constructor, Resolver, Arc<IndexMap<Arc<str>, Value>>)> {
    let constructor: Constructor = {
        let class = class.clone().unbind();
        Arc::new(move |args, _, _| Python::attach(|py| {
            let args = PyTuple::new(py, args.iter().map(|arg| ev_to_py(py, arg.clone())).collect::<PyResult<Vec<_>>>()?)?;
            py_to_ev(py, class.bind(py).call1(args)?.unbind())
        }).map_err(from_py_err))
    };
    let resolver: Resolver = {
        let class = class.clone().unbind();
        Arc::new(move |properties, _| Python::attach(|py| {
            let class = class.bind(py);
            let properties = properties_dict(py, properties)?;
            let object = if class.hasattr("from_formula")? {
                class.call_method1("from_formula", (properties,))?
            } else {
                class.call((), Some(&properties))?
            };
            py_to_ev(py, object.unbind())
        }).map_err(from_py_err))
    };

    let getattr_static = py.import("inspect")?.getattr("getattr_static")?;
    let builtins = py.import("builtins")?;
    let (classmethod, staticmethod) = (builtins.getattr("classmethod")?, builtins.getattr("staticmethod")?);
    let mut static_methods = IndexMap::new();
    for member in class.dir()? {
        let member: String = member.extract()?;
        if member.starts_with('_') {
            continue;
        }
        let raw = getattr_static.call1((class, member.as_str()))?;
        if raw.is_instance(&classmethod)? || raw.is_instance(&staticmethod)? {
            let method = class.getattr(member.as_str())?.unbind();
            let function = wrap_callable(&member, method, 1, Some(Type::Obj(path.clone())));
            static_methods.insert(Arc::from(member), Value::Func(Arc::new(function)));
        }
    }
    Ok((constructor, resolver, Arc::new(static_methods)))
}

/// The properties of an object as a Python dictionary.
fn properties_dict<'py>(py: Python<'py>, properties: &Properties) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in properties {
        dict.set_item(key.as_ref(), ev_to_py(py, value.clone())?)?;
    }
    Ok(dict)
}

/// The dunder methods of a binary operator: with the object on the left, then on the right.
fn dunders(operator: BinaryOperator) -> Option<(&'static str, &'static str)> {
    use BinaryOperator as B;
    Some(match operator {
        B::Add => ("__add__", "__radd__"),
        B::Subtract => ("__sub__", "__rsub__"),
        B::Multiply => ("__mul__", "__rmul__"),
        B::Divide => ("__truediv__", "__rtruediv__"),
        B::FloorDivide => ("__floordiv__", "__rfloordiv__"),
        B::Modulo => ("__mod__", "__rmod__"),
        B::Power => ("__pow__", "__rpow__"),
        B::BitAnd => ("__and__", "__rand__"),
        B::BitOr => ("__or__", "__ror__"),
        B::BitXor => ("__xor__", "__rxor__"),
        B::LeftShift => ("__lshift__", "__rlshift__"),
        B::RightShift => ("__rshift__", "__rrshift__"),
        B::Equal => ("__eq__", "__eq__"),
        B::NotEqual => ("__ne__", "__ne__"),
        // The right-hand forms are the reflections Python uses: `x < obj` is `obj > x`.
        B::Less => ("__lt__", "__gt__"),
        B::LessEqual => ("__le__", "__ge__"),
        B::Greater => ("__gt__", "__lt__"),
        B::GreaterEqual => ("__ge__", "__le__"),
        _ => return None,
    })
}

/// Calls the dunder method `name` of `object`'s class, as Python's operators do. `None` when
/// the class has no such method or it returns `NotImplemented`.
fn dunder<'py>(object: &Bound<'py, PyAny>, name: &str, argument: Option<Bound<'py, PyAny>>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(method) = object.get_type().getattr(name) else {
        return Ok(None);
    };
    let result = match argument {
        Some(argument) => method.call1((object, argument))?,
        None => method.call1((object,))?,
    };
    Ok(if result.is(&object.py().NotImplemented()) { None } else { Some(result) })
}

/// An instance of a registered Python class, held by a formula value.
#[derive(Debug)]
pub struct PyObj {
    pub object: Py<PyAny>,
    path: Namespace,
}

impl PyObj {
    pub fn new(object: Py<PyAny>, path: Namespace) -> Self {
        Self { object, path }
    }

    /// Runs `operation` on the Python object, turning a Python exception into a host error.
    fn with<R>(&self, operation: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<R>) -> Result<R> {
        Python::attach(|py| operation(self.object.bind(py))).map_err(from_py_err)
    }

    fn unsupported(&self, operator: &'static str, left: Message, right: Option<Message>) -> Error {
        Error::Obj(ObjError::UnsupportedOperation { operator, left, right })
    }
}

impl fmt::Display for PyObj {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.display())
    }
}

impl TypeObj for PyObj {
    /// Every Python class shares this Rust type; [`type_path`](TypeObj::type_path) gives the
    /// registered path of the object's class.
    const NAME: &'static str = "PyObject";

    // The engine registers each class with its own constructor and resolver: see `class_type`.
    fn constructor() -> Constructor {
        Arc::new(|_, _, _| Err(Error::InvalidOperation(Message::Static("Register Python classes with `Engine.register`"))))
    }
    fn resolver() -> Resolver {
        Arc::new(|_, _| Err(Error::InvalidOperation(Message::Static("Register Python classes with `Engine.register`"))))
    }

    /// By class path, then with the class's `==` and `<`. Objects Python cannot hash or order
    /// fall back to their identity, so the order stays total.
    fn total_cmp(&self, rhs: &Self) -> Ordering {
        self.path.cmp(&rhs.path).then_with(|| Python::attach(|py| {
            let (left, right) = (self.object.bind(py), rhs.object.bind(py));
            let identity = || (left.as_ptr() as usize).cmp(&(right.as_ptr() as usize));
            if left.is(right) || left.hash().is_err() || right.hash().is_err() {
                return identity();
            }
            if left.eq(right).unwrap_or(false) {
                Ordering::Equal
            } else if left.lt(right).unwrap_or(false) {
                Ordering::Less
            } else if right.lt(left).unwrap_or(false) {
                Ordering::Greater
            } else {
                identity()
            }
        }))
    }

    /// `to_formula()` when the class defines it, which returns a dictionary; otherwise the
    /// public attributes of the instance.
    fn ser(&self) -> Result<Properties> {
        self.with(|object| {
            let state = if object.hasattr("to_formula")? {
                object.call_method0("to_formula")?
            } else {
                object.getattr("__dict__")?
            };
            let mut properties = Properties::new();
            for (key, value) in state.cast::<PyDict>()?.iter() {
                let key: String = key.extract()?;
                if !key.starts_with('_') {
                    properties.insert(key.into(), py_to_ev(object.py(), value.unbind())?);
                }
            }
            Ok(properties)
        })
    }

    fn try_binary(&self, op: BinaryOperator, rhs: &Value) -> Result<Value> {
        if let Some((name, _)) = dunders(op) {
            let result = self.with(|object| {
                let rhs = ev_to_py(object.py(), rhs.clone())?.into_bound(object.py());
                dunder(object, name, Some(rhs))?.map(|result| py_to_ev(object.py(), result.unbind())).transpose()
            })?;
            if let Some(result) = result {
                return Ok(result);
            }
        }
        Err(self.unsupported(op.symbol(), Message::Shared(self.type_name().clone()), Some(Message::Shared(rhs.type_name()))))
    }

    fn try_binary_r(&self, op: BinaryOperator, lhs: &Value) -> Result<Value> {
        let name = match op {
            BinaryOperator::In => Some("__contains__"),
            op => dunders(op).map(|(_, name)| name),
        };
        if let Some(name) = name {
            let result = self.with(|object| {
                let lhs = ev_to_py(object.py(), lhs.clone())?.into_bound(object.py());
                match dunder(object, name, Some(lhs))? {
                    Some(result) if op == BinaryOperator::In => Ok(Some(Value::Bool(result.is_truthy()?))),
                    Some(result) => py_to_ev(object.py(), result.unbind()).map(Some),
                    None => Ok(None),
                }
            })?;
            if let Some(result) = result {
                return Ok(result);
            }
        }
        Err(self.unsupported(op.symbol(), Message::Shared(lhs.type_name()), Some(Message::Shared(self.type_name().clone()))))
    }

    fn try_unary(&self, op: UnaryOperator) -> Result<Value> {
        let name = match op {
            UnaryOperator::Negative => Some("__neg__"),
            UnaryOperator::Positive => Some("__pos__"),
            UnaryOperator::BitwiseNot => Some("__invert__"),
            _ => None,
        };
        if let Some(name) = name {
            let result = self.with(|object| dunder(object, name, None)?.map(|result| py_to_ev(object.py(), result.unbind())).transpose())?;
            if let Some(result) = result {
                return Ok(result);
            }
        }
        Err(self.unsupported(op.symbol(), Message::Shared(self.type_name().clone()), None))
    }

    fn truthy(&self) -> Result<bool> {
        self.with(|object| object.is_truthy())
    }

    fn index(&self, key: &Value) -> Result<Value> {
        let result = self.with(|object| {
            let key = ev_to_py(object.py(), key.clone())?.into_bound(object.py());
            dunder(object, "__getitem__", Some(key))?.map(|result| py_to_ev(object.py(), result.unbind())).transpose()
        })?;
        result.ok_or(Error::InvalidOperation(Message::Static("This Python object does not support indexing")))
    }

    /// A public attribute: one starting with `_` stays hidden from formulas. A callable
    /// attribute, such as a method, becomes a function.
    fn get_member(&self, member: Index) -> Result<Value> {
        let unknown = |member| Error::Lookup(LookupError::UnknownMember { member, value: Message::Shared(self.type_name().clone()) });
        let Index::String(name) = &member else {
            return Err(unknown(member));
        };
        if name.starts_with('_') {
            return Err(unknown(member));
        }
        let attribute = Python::attach(|py| -> PyResult<Option<Value>> {
            let object = self.object.bind(py);
            let attribute = match object.getattr(name.as_ref()) {
                Ok(attribute) => attribute,
                Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) => return Ok(None),
                Err(error) => return Err(error),
            };
            if attribute.is_callable() {
                Ok(Some(Value::Func(Arc::new(wrap_callable(name, attribute.unbind(), 0, None)))))
            } else {
                py_to_ev(py, attribute.unbind()).map(Some)
            }
        }).map_err(from_py_err)?;
        attribute.ok_or_else(|| unknown(member))
    }

    fn slice(&self, start: Option<Value>, end: Option<Value>, step: Option<Value>) -> Result<Value> {
        let result = self.with(|object| {
            let py = object.py();
            let bound = |value: Option<Value>| value.map(|value| ev_to_py(py, value)).transpose();
            let slice = py.import("builtins")?.getattr("slice")?.call1((bound(start)?, bound(end)?, bound(step)?))?;
            dunder(object, "__getitem__", Some(slice))?.map(|result| py_to_ev(py, result.unbind())).transpose()
        })?;
        result.ok_or(Error::InvalidOperation(Message::Static("This Python object does not support slicing")))
    }

    fn is_callable(&self) -> bool {
        Python::attach(|py| self.object.bind(py).is_callable())
    }

    fn call(&self, args: &[Value], _eng: &mut Engine, _env: &Env) -> Result<Value> {
        self.with(|object| {
            let py = object.py();
            let args = PyTuple::new(py, args.iter().map(|arg| ev_to_py(py, arg.clone())).collect::<PyResult<Vec<_>>>()?)?;
            py_to_ev(py, object.call1(args)?.unbind())
        })
    }

    fn type_path(&self) -> &Namespace {
        &self.path
    }

    // A class's methods are attributes of its instances, and its static methods are
    // registered with the class: see `class_type`.
    fn method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
        Arc::default()
    }
    fn static_method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
        Arc::default()
    }

    fn display(&self) -> String {
        Python::attach(|py| self.object.bind(py).str().map(|text| text.to_string()))
            .unwrap_or_else(|_| format!("<{} object>", PathDisplay(&self.path)))
    }
    fn display_raw(&self) -> String {
        self.display()
    }
    fn repr(&self) -> Arc<str> {
        Python::attach(|py| self.object.bind(py).repr().map(|text| text.to_string()))
            .unwrap_or_else(|_| format!("<{} object>", PathDisplay(&self.path)))
            .into()
    }

    /// Calls the Python type of the same name: `int(obj)` calls Python's `int(obj)`.
    fn convert(&self, tp: &Type, _eng: &Engine) -> Result<Value> {
        let name = match tp {
            Type::Int => "int",
            Type::Float => "float",
            Type::Str => "str",
            Type::List => "list",
            Type::Dict => "dict",
            _ => return Err(Error::Type(Message::Owned(format!("Cannot convert a {} to {}", PathDisplay(&self.path), tp)))),
        };
        self.with(|object| {
            let py = object.py();
            py_to_ev(py, py.import("builtins")?.getattr(name)?.call1((object,))?.unbind())
        })
    }

    /// Python's hash, consistent with `==`; the identity for an object Python cannot hash,
    /// matching [`total_cmp`](TypeObj::total_cmp).
    fn hash_properties(&self, state: &mut dyn Hasher) {
        Python::attach(|py| {
            let object = self.object.bind(py);
            match object.hash() {
                Ok(hash) => state.write_isize(hash),
                Err(_) => state.write_usize(object.as_ptr() as usize),
            }
        })
    }
}
