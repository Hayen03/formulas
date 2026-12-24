use std::{sync::Arc};

use pyo3::{IntoPyObjectExt, prelude::*, types::{PyBool, PyDict, PyInt, PyList, PyTuple, PyType}};
use indexmap::IndexMap;

#[pyclass]
pub struct Type {
    inner: formulas::Type,
}

#[pymethods]
impl Type {
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.inner.name().to_string())
    }
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(format!("{:?}", self.inner))
    }

    pub fn __eq__<'py>(&self, py: Python<'py>, other: Py<PyAny>) -> bool {
        if let Ok(other) = other.extract::<PyRef<Type>>(py) {
            return self.inner == other.inner;
        }
        let bind = other.bind(py);
        if let Ok(ty) = bind.cast::<PyType>() {
            if let Ok(name) = ty.name() {
                use formulas::Type;
                return match &self.inner {
                    Type::Int => name == "int",
                    Type::Float => name == "float",
                    Type::Str => name == "str",
                    Type::Bool => name == "bool",
                    Type::Null => name == "NoneType",
                    Type::List => name == "list",
                    Type::Dict => name == "dict",
                    Type::Func => name == "Function",
                    Type::Type => name == "Type",
                    Type::Obj(path) => name == formulas::PathDisplay(path).to_string().as_str(),
                    _ => false,
                };
            } else {
                return false;
            }
        } else {
            return false;
        }
    }

    pub fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.inner.hash(&mut hasher);
        hasher.finish()
    }

    #[classattr]
    pub const INT: Self = Self { inner: formulas::Type::Int };
    #[classattr]
    pub const FLOAT: Self = Self { inner: formulas::Type::Float };
    #[classattr]
    pub const STRING: Self = Self { inner: formulas::Type::Str };
    #[classattr]
    pub const CHAR: Self = Self { inner: formulas::Type::Char };
    #[classattr]
    pub const BOOL: Self = Self { inner: formulas::Type::Bool };
    #[classattr]
    pub const NULL: Self = Self { inner: formulas::Type::Null };
    #[classattr]
    pub const LIST: Self = Self { inner: formulas::Type::List };
    #[classattr]
    pub const DICT: Self = Self { inner: formulas::Type::Dict };
    #[classattr]
    pub const FUNC: Self = Self { inner: formulas::Type::Func };
    #[classattr]
    pub const TYPE: Self = Self { inner: formulas::Type::Type };
}

/// An object of a custom type defined in Rust ([`formulas::TypeObj`]). Python can hold it,
/// compare and hash it, and pass it back into formulas.
/// A formula character: `Char("a")` or `Char(97)`. Formulas give their characters back as
/// `Char`, and take one wherever a character is expected.
#[pyclass(frozen)]
pub struct Char {
    inner: char,
}

#[pymethods]
impl Char {
    #[new]
    pub fn new(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(text) = value.extract::<String>() {
            let mut characters = text.chars();
            return match (characters.next(), characters.next()) {
                (Some(inner), None) => Ok(Self { inner }),
                _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Char takes a string of one character, got {} characters", text.chars().count()))),
            };
        }
        if !value.is_instance_of::<PyBool>() && let Ok(code) = value.extract::<i64>() {
            return u32::try_from(code)
                .ok()
                .and_then(char::from_u32)
                .map(|inner| Self { inner })
                .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("{code} is not a Unicode scalar value")));
        }
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>("Char takes a string of one character or a code point"))
    }
    pub fn __str__(&self) -> String {
        self.inner.to_string()
    }
    pub fn __repr__(&self) -> String {
        format!("Char({:?})", self.inner.to_string())
    }
    /// The code point, as `int(c'a')` gives it in a formula.
    pub fn __int__(&self) -> u32 {
        self.inner as u32
    }
    /// Compares with characters and strings as the string holding only the character, as in
    /// formulas: `Char("a") == "a"` and `Char("a") < "b"`.
    pub fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: pyo3::basic::CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        let other = if let Ok(other) = other.extract::<PyRef<Char>>() {
            other.inner.to_string()
        } else if let Ok(text) = other.extract::<String>() {
            text
        } else {
            return Ok(py.NotImplemented());
        };
        op.matches(self.inner.to_string().as_str().cmp(other.as_str())).into_py_any(py)
    }
    /// Hashes like the string holding only the character, since they are equal.
    pub fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        pyo3::types::PyString::new(py, &self.inner.to_string()).hash()
    }
}

#[pyclass(frozen)]
pub struct Object {
    inner: formulas::Obj,
}

#[pymethods]
impl Object {
    pub fn __str__(&self) -> String {
        self.inner.display_raw()
    }
    pub fn __repr__(&self) -> String {
        self.inner.repr().to_string()
    }
    /// The name of the object's type.
    #[getter]
    pub fn type_name(&self) -> String {
        self.inner.type_name_str().to_owned()
    }
    /// `False` for a deserialized object not yet rebuilt by an engine.
    #[getter]
    pub fn is_resolved(&self) -> bool {
        self.inner.is_resolved()
    }
    pub fn __eq__(&self, other: PyRef<'_, Object>) -> bool {
        self.inner.total_cmp(&other.inner) == std::cmp::Ordering::Equal
    }
    pub fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.inner.hash(&mut hasher);
        hasher.finish()
    }
}

#[pyclass]
pub struct Function {
    inner: Arc<formulas::Function>,
}

#[pymethods]
impl Function {
    pub fn __str__(&self) -> PyResult<String> {
        Ok(format!("{:?}", self.inner))
    }
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(format!("{:?}", self.inner))
    }

    #[staticmethod]
    pub fn wrap(name: &str, f: Py<PyAny>) -> PyResult<Function> {
        Ok(Function { inner: Arc::new(wrap_callable(name, f, 0, None)) })
    }
}

/// Makes the Python callable `f` a formula built-in named `name`, a method of `ty` when given.
/// The first `skip` arguments are left out of the Python call, such as the type value a
/// static method receives.
pub fn wrap_callable(name: &str, f: Py<PyAny>, skip: usize, ty: Option<formulas::Type>) -> formulas::Function {
    let inner = move |args: &[formulas::Value], _engine: &mut formulas::Engine, _env: &formulas::Env| -> formulas::Result<formulas::Value> {
        Python::attach(|py| {
            let py_args = args
                .iter()
                .skip(skip)
                .map(|arg| ev_to_py(py, arg.clone()))
                .collect::<PyResult<Vec<_>>>()
                .map_err(crate::errors::from_py_err)?;
            let py_args = PyTuple::new(py, py_args)
                .map_err(crate::errors::from_py_err)?;
            let result = f.call1(py, py_args)
                .map_err(crate::errors::from_py_err)?;
            py_to_ev(py, result).map_err(crate::errors::from_py_err)
        })
    };
    formulas::Function::Builtin { namespace: formulas::root(), name: Arc::from(name), ty, func: Arc::new(inner) }
}

pub fn ev_to_py(py: Python<'_>, value: formulas::Value) -> PyResult<Py<PyAny>> {
    match value {
        formulas::Value::Int(i) => i.into_py_any(py),
        formulas::Value::Float(f) => f.into_py_any(py),
        formulas::Value::String(s) => s.into_py_any(py),
        formulas::Value::Char(c) => Ok(Py::new(py, Char { inner: c })?.into()),
        formulas::Value::Bool(b) => b.into_py_any(py),
        formulas::Value::Null => Ok(py.None()),
        formulas::Value::List { list: l, .. } => {
            let py_list = PyList::empty(py);
            for item in l.iter() {
                py_list.append(ev_to_py(py, item.clone())?)?;
            }
            Ok(py_list.into())
        }
        formulas::Value::Dict { dict: d, .. } => {
            let py_dict = PyDict::new(py);
            for (k, v) in d.iter() {
                let k = ev_to_py(py, k.0.clone())?;
                let v = ev_to_py(py, v.clone())?;
                py_dict.set_item(k, v)?;
            }
            Ok(py_dict.into())
        }
        formulas::Value::Func(f) => {
            Ok(Py::new(py, Function { inner: f })?.into())
        }
        formulas::Value::Type(t) => {
            Ok(Py::new(py, Type { inner: t })?.into())
        }
        formulas::Value::Obj(obj) => {
            // An instance of a registered Python class comes back as itself.
            if let Ok(object) = obj.cast::<crate::objects::PyObj>() {
                return Ok(object.object.clone_ref(py));
            }
            Ok(Py::new(py, Object { inner: obj })?.into())
        }
        _ => Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>("This formula value has no Python form")),
    }
}

pub fn py_to_ev<'py>(py: Python<'py>, value: Py<PyAny>) -> PyResult<formulas::Value> {
    let value = value.bind(py);
    // First, so a registered class keeps its instances whole even when it converts to a
    // number or a sequence.
    if let Some(path) = crate::objects::registered_path(value) {
        let object = crate::objects::PyObj::new(value.clone().unbind(), path);
        return Ok(formulas::Value::Obj(formulas::Obj::wrap(object)));
    }
    if let Ok(c) = value.extract::<PyRef<Char>>() {
        Ok(formulas::Value::Char(c.inner))
    } else if let Ok(b) = value.cast::<PyBool>() {
        Ok(formulas::Value::Bool(b.is_true()))
    } else if let Ok(i) = value.cast::<PyInt>() {
        if i.compare(i64::MAX)? == std::cmp::Ordering::Greater {
            return Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>("Integer overflow"));
        }
        if i.compare(i64::MIN)? == std::cmp::Ordering::Less {
            return Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>("Integer underflow"));
        }
        Ok(formulas::Value::Int(i.extract()?))
    } else if let Ok(f) = value.extract::<f64>() {
        Ok(formulas::Value::Float(f))
    } else if let Ok(s) = value.extract::<String>() {
        Ok(formulas::Value::String(s.into()))
    } else if value.is_none() {
        Ok(formulas::Value::Null)
    } else if let Ok(list) = value.extract::<Vec<Py<PyAny>>>() {
        let mut vec = Vec::new();
        for item in list.iter() {
            vec.push(py_to_ev(py, item.clone_ref(py))?);
        }
        Ok(formulas::Value::list(vec.into()))
    } else if let Ok(dict) = value.cast::<PyDict>() {
        let mut map = IndexMap::new();
        for (k, v) in dict.iter() {
            let key = py_to_ev(py, k.unbind())?;
            let val = py_to_ev(py, v.unbind())?;
            map.insert(formulas::Key(key), val);
        }
        Ok(formulas::Value::dict(map.into()))
    } else if let Ok(f) = value.extract::<PyRef<Function>>() {
        Ok(formulas::Value::Func(f.inner.clone()))
    } else if let Ok(t) = value.extract::<PyRef<Type>>() {
        Ok(formulas::Value::Type(t.inner.clone()))
    } else if let Ok(obj) = value.extract::<PyRef<Object>>() {
        Ok(formulas::Value::Obj(obj.inner.clone()))
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>("Unsupported type"))
    }
}