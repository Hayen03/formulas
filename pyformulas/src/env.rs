use std::sync::{Arc, RwLock};

use pyo3::{exceptions::{PyKeyError, PyTypeError, PyValueError}, prelude::*, types::{PyDict, PyTuple}};
use typed_arena::Arena;

use crate::values::{ev_to_py, py_to_ev};

/// A scope: its own variables, plus parents searched in order when a name is missing.
/// The parents are fixed at creation, so the graph can never contain a cycle;
/// the variables can change, and children see those changes (like `collections.ChainMap`).
#[pyclass(frozen, mapping)]
pub struct Env {
    vars: RwLock<formulas::Env<'static>>,
    parents: Vec<Py<Env>>,
    read_only: bool,
}

impl Env {
    fn from_parts(vars: formulas::Env<'static>, parents: Vec<Py<Env>>, read_only: bool) -> Self {
        Self { vars: RwLock::new(vars), parents, read_only }
    }

    fn insert(&self, key: Arc<str>, value: formulas::Value) -> PyResult<()> {
        if self.read_only {
            return Err(PyTypeError::new_err("this environment is read-only"));
        }
        self.vars.write().unwrap().insert(key, value)
            .map_err(|err| Python::attach(|py| crate::errors::to_py_err(py, err.into())))
    }

    fn insert_dict(&self, py: Python<'_>, dict: &Bound<'_, PyDict>) -> PyResult<()> {
        for (key, value) in dict.iter() {
            let key: String = key.extract()?;
            self.insert(key.into(), py_to_ev(py, value.unbind())?)?;
        }
        Ok(())
    }

    /// Builds the borrowed `formulas::Env` chain for this node inside `arena`.
    /// Each node's own variables are cloned (cheap: they are behind an `Arc`).
    pub(crate) fn materialize<'a>(
        &self,
        py: Python<'_>,
        arena: &'a Arena<formulas::Env<'a>>,
    ) -> &'a formulas::Env<'a> {
        let mut env: formulas::Env<'a> = self.vars.read().unwrap().clone();
        for parent in &self.parents {
            env = env.with_parent(parent.get().materialize(py, arena));
        }
        arena.alloc(env)
    }

    /// Flattens this node and its parents into one owned environment.
    pub(crate) fn to_owned_env(&self, py: Python<'_>) -> formulas::Env<'static> {
        let arena = Arena::new();
        self.materialize(py, &arena).solidified()
    }

    /// Reads `key` as a formula reads it: a plain name, `geo::x` or `::x`.
    fn lookup(&self, py: Python<'_>, key: &str) -> Option<formulas::Value> {
        let arena = Arena::new();
        let env = self.materialize(py, &arena);
        let (rooted, path) = match key.strip_prefix("::") {
            Some(rest) => (true, rest),
            None => (false, key),
        };
        if !rooted && !path.contains("::") {
            return env.get(path).cloned();
        }
        let segments = formulas::parse_path(path)?;
        let (name, namespace) = segments.split_last()?;
        env.get_path(namespace, name).cloned()
    }

    pub(crate) fn child_of(py: Python<'_>, parent: Py<Env>, vars: &Bound<'_, PyDict>) -> PyResult<Self> {
        let env = Env::from_parts(formulas::Env::new(), vec![parent], false);
        env.insert_dict(py, vars)?;
        Ok(env)
    }

    /// Accepts an `Env`, a `dict`, or `None` (an empty scope).
    pub(crate) fn coerce(py: Python<'_>, value: Option<&Bound<'_, PyAny>>) -> PyResult<Py<Env>> {
        match value {
            None => Py::new(py, Env::from_parts(formulas::Env::new(), Vec::new(), false)),
            Some(value) => {
                if let Ok(env) = value.cast::<Env>() {
                    return Ok(env.clone().unbind());
                }
                let dict = value.cast::<PyDict>().map_err(|_| {
                    PyTypeError::new_err("expected an Env or a dict")
                })?;
                let env = Env::from_parts(formulas::Env::new(), Vec::new(), false);
                env.insert_dict(py, dict)?;
                Py::new(py, env)
            }
        }
    }
}

#[pymethods]
impl Env {
    /// `Env(*parents, **vars)`: each parent is an `Env` or a dict, searched in order.
    #[new]
    #[pyo3(signature = (*parents, **vars))]
    fn new(
        py: Python<'_>,
        parents: &Bound<'_, PyTuple>,
        vars: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let parents = parents.iter()
            .map(|parent| Env::coerce(py, Some(&parent)))
            .collect::<PyResult<Vec<_>>>()?;
        let env = Env::from_parts(formulas::Env::new(), parents, false);
        if let Some(vars) = vars { env.insert_dict(py, vars)?; }
        Ok(env)
    }

    /// A new child scope of this one: `scope.child(x=1)`.
    #[pyo3(signature = (vars=None, **kwargs))]
    fn child(
        slf: &Bound<'_, Self>,
        vars: Option<&Bound<'_, PyDict>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let py = slf.py();
        let env = Env::from_parts(formulas::Env::new(), vec![slf.clone().unbind()], false);
        if let Some(vars) = vars { env.insert_dict(py, vars)?; }
        if let Some(kwargs) = kwargs { env.insert_dict(py, kwargs)?; }
        Ok(env)
    }

    #[getter]
    fn parents(&self, py: Python<'_>) -> Vec<Py<Env>> {
        self.parents.iter().map(|parent| parent.clone_ref(py)).collect()
    }

    /// `env.namespaced(path, *parents, **vars)`: like `Env(*parents, **vars)`, with this
    /// scope's own variables in the namespace `path`, such as `"geo"` or `"geo::units"`:
    /// formulas read them as `geo::x`. `""` is the root namespace, read as `x` and `::x`.
    #[staticmethod]
    #[pyo3(signature = (path, *parents, **vars))]
    fn namespaced(
        py: Python<'_>,
        path: &str,
        parents: &Bound<'_, PyTuple>,
        vars: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let invalid = || PyValueError::new_err(format!("`{path}` cannot name a namespace: each segment must be an identifier"));
        let segments = formulas::parse_path(path).ok_or_else(invalid)?;
        let segments = segments.iter().map(|segment| segment.as_ref()).collect::<Vec<_>>();
        let inner = formulas::Env::new().with_namespace(&segments).map_err(|_| invalid())?;
        let parents = parents.iter()
            .map(|parent| Env::coerce(py, Some(&parent)))
            .collect::<PyResult<Vec<_>>>()?;
        let env = Env::from_parts(inner, parents, false);
        if let Some(vars) = vars { env.insert_dict(py, vars)?; }
        Ok(env)
    }

    /// The namespace of this scope's own variables, as `"geo::units"`; `""` for the root
    /// namespace, and `None` when they are free.
    #[getter]
    fn namespace(&self) -> Option<String> {
        self.vars.read().unwrap().namespace().map(|namespace| formulas::PathDisplay(namespace).to_string())
    }

    /// `env[key]` reads `key` as a formula reads it: `env["x"]`, `env["geo::x"]`, `env["::x"]`.
    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match self.lookup(py, key) {
            Some(value) => ev_to_py(py, value),
            None => Err(PyKeyError::new_err(key.to_owned())),
        }
    }

    fn __setitem__(&self, py: Python<'_>, key: String, value: Py<PyAny>) -> PyResult<()> {
        self.insert(key.into(), py_to_ev(py, value)?)
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> bool {
        self.lookup(py, key).is_some()
    }

    #[pyo3(signature = (vars=None, **kwargs))]
    fn update(&self, py: Python<'_>, vars: Option<&Bound<'_, PyDict>>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        if let Some(vars) = vars { self.insert_dict(py, vars)?; }
        if let Some(kwargs) = kwargs { self.insert_dict(py, kwargs)?; }
        Ok(())
    }

    fn __repr__(&self) -> String {
        let vars = self.vars.read().unwrap();
        if self.read_only {
            return "Env.builtins".to_owned();
        }
        format!("Env(<{} names>, parents={})", vars.vars.len(), self.parents.len())
    }

    /// The built-in functions, as a read-only scope to use as a parent.
    #[classattr]
    fn builtins(py: Python<'_>) -> PyResult<Py<Env>> {
        Py::new(py, Env::from_parts(formulas::GLOBAL_ENV.clone(), Vec::new(), true))
    }
}
