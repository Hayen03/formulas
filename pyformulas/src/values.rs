use std::{sync::Arc};

use pyo3::{IntoPyObjectExt, prelude::*, types::{PyBool, PyDict, PyInt, PyList, PyTuple, PyType}};
use indexmap::IndexMap;

#[pyclass]
pub struct Type {
    inner: formulas::EvalType,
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
                use formulas::EvalType;
                return match self.inner {
                    EvalType::Int => name == "int",
                    EvalType::Float => name == "float",
                    EvalType::Str => name == "str",
                    EvalType::Bool => name == "bool",
                    EvalType::Null => name == "NoneType",
                    EvalType::List => name == "list",
                    EvalType::Dict => name == "dict",
                    EvalType::Func => name == "Function",
                    EvalType::Type => name == "Type",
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
    pub const INT: Self = Self { inner: formulas::EvalType::Int };
    #[classattr]
    pub const FLOAT: Self = Self { inner: formulas::EvalType::Float };
    #[classattr]
    pub const STRING: Self = Self { inner: formulas::EvalType::Str };
    #[classattr]
    pub const BOOL: Self = Self { inner: formulas::EvalType::Bool };
    #[classattr]
    pub const NULL: Self = Self { inner: formulas::EvalType::Null };
    #[classattr]
    pub const LIST: Self = Self { inner: formulas::EvalType::List };
    #[classattr]
    pub const DICT: Self = Self { inner: formulas::EvalType::Dict };
    #[classattr]
    pub const FUNC: Self = Self { inner: formulas::EvalType::Func };
    #[classattr]
    pub const TYPE: Self = Self { inner: formulas::EvalType::Type };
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
        let inner = move |args: &[formulas::EvalValue], _engine: &mut formulas::FormulaEngine, _env: &formulas::Env| -> formulas::Result<formulas::EvalValue> {
            Python::attach(|py| {
                let py_args = args
                    .iter()
                    .map(|arg| ev_to_py(py, arg.clone()))
                    .collect::<PyResult<Vec<_>>>()
                    .map_err(|err| formulas::Error::Misc { message: err.to_string() })?;
                let py_args = PyTuple::new(py, py_args)
                    .map_err(|err| formulas::Error::Misc { message: err.to_string() })?;
                let result = f.call1(py, py_args)
                    .map_err(|err| formulas::Error::Misc { message: err.to_string() })?;
                py_to_ev(py, result).map_err(|err| formulas::Error::Misc { message: err.to_string() })
            })
        };
        let func = formulas::Function::Builtin(Arc::from(name), Arc::new(inner));
        Ok(Function { inner: Arc::new(func) })
    }
}

pub fn ev_to_py(py: Python<'_>, value: formulas::EvalValue) -> PyResult<Py<PyAny>> {
    match value {
        formulas::EvalValue::Int(i) => i.into_py_any(py),
        formulas::EvalValue::Float(f) => f.into_py_any(py),
        formulas::EvalValue::String(s) => s.into_py_any(py),
        formulas::EvalValue::Bool(b) => b.into_py_any(py),
        formulas::EvalValue::Null => Ok(py.None()),
        formulas::EvalValue::Array(l) => {
            let py_list = PyList::empty(py);
            for item in l.iter() {
                py_list.append(ev_to_py(py, item.clone())?)?;
            }
            Ok(py_list.into())
        }
        formulas::EvalValue::Object(d) => {
            let py_dict = PyDict::new(py);
            for (k, v) in d.iter() {
                let k = ev_to_py(py, k.0.clone())?;
                let v = ev_to_py(py, v.clone())?;
                py_dict.set_item(k, v)?;
            }
            Ok(py_dict.into())
        }
        formulas::EvalValue::Func(f) => {
            Ok(Py::new(py, Function { inner: f })?.into())
        }
        formulas::EvalValue::Type(t) => {
            Ok(Py::new(py, Type { inner: t })?.into())
        }
    }
}

pub fn py_to_ev<'py>(py: Python<'py>, value: Py<PyAny>) -> PyResult<formulas::EvalValue> {
    let value = value.bind(py);
    if let Ok(b) = value.cast::<PyBool>() {
        Ok(formulas::EvalValue::Bool(b.is_true()))
    } else if let Ok(i) = value.cast::<PyInt>() {
        if i.compare(i64::MAX)? == std::cmp::Ordering::Greater {
            return Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>("Integer overflow"));
        }
        if i.compare(i64::MIN)? == std::cmp::Ordering::Less {
            return Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>("Integer underflow"));
        }
        Ok(formulas::EvalValue::Int(i.extract()?))
    } else if let Ok(f) = value.extract::<f64>() {
        Ok(formulas::EvalValue::Float(f))
    } else if let Ok(s) = value.extract::<String>() {
        Ok(formulas::EvalValue::String(s.into()))
    } else if value.is_none() {
        Ok(formulas::EvalValue::Null)
    } else if let Ok(list) = value.extract::<Vec<Py<PyAny>>>() {
        let mut vec = Vec::new();
        for item in list.iter() {
            vec.push(py_to_ev(py, item.clone_ref(py))?);
        }
        Ok(formulas::EvalValue::Array(vec.into()))
    } else if let Ok(dict) = value.cast::<PyDict>() {
        let mut map = IndexMap::new();
        for (k, v) in dict.iter() {
            let key = py_to_ev(py, k.unbind())?;
            let val = py_to_ev(py, v.unbind())?;
            map.insert(formulas::EvalKey(key), val);
        }
        Ok(formulas::EvalValue::Object(map.into()))
    } else if let Ok(f) = value.extract::<PyRef<Function>>() {
        Ok(formulas::EvalValue::Func(f.inner.clone()))
    } else if let Ok(t) = value.extract::<PyRef<Type>>() {
        Ok(formulas::EvalValue::Type(t.inner))
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>("Unsupported type"))
    }
}