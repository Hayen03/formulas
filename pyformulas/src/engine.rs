use std::sync::Arc;

use pyo3::{exceptions::PyValueError, prelude::*, types::{PyDict, PyType}};
use typed_arena::Arena;

use crate::{env::Env, errors::to_py_err, expr::Expr, values::ev_to_py};

#[pyclass]
pub struct Engine {
    inner: formulas::Engine,
}

#[pymethods]
impl Engine {
    /// `globals` may be an `Env` or a dict. It is placed in front of the built-ins
    /// unless `builtins=False`.
    #[new]
    #[pyo3(signature = (seed=None, *, globals=None, builtins=true, max_steps=None, max_mem=None, max_rec=None, allow_alloc=None))]
    pub fn new(
        py: Python<'_>,
        seed: Option<u64>,
        globals: Option<&Bound<'_, PyAny>>,
        builtins: bool,
        max_steps: Option<u64>,
        max_mem: Option<usize>,
        max_rec: Option<usize>,
        allow_alloc: Option<bool>,
    ) -> PyResult<Self> {
        let mut inner = formulas::Engine::new(seed);
        if !builtins {
            inner = inner.without_namespaces();
        }
        if globals.is_some() || !builtins {
            let user = Env::coerce(py, globals)?;
            let globals = if builtins {
                let arena = Arena::new();
                let user = user.get().materialize(py, &arena);
                user.clone().with_parent(&formulas::GLOBAL_ENV).solidified()
            } else {
                user.get().to_owned_env(py)
            };
            inner = inner.with_globals(globals);
        }
        if let Some(max_steps) = max_steps {
            inner = inner.with_max_steps(if max_steps == 0 { None } else { Some(max_steps) });
        }
        if let Some(max_mem) = max_mem {
            inner = inner.with_max_alloc(if max_mem == 0 { None } else { Some(max_mem) });
        }
        if let Some(max_rec) = max_rec {
            inner = inner.with_max_rec(max_rec);
        }
        if let Some(allow_alloc) = allow_alloc {
            inner = inner.with_allow_alloc(allow_alloc);
        }
        Ok(Self { inner })
    }

    /// `register(cls, name=None)`: makes the Python class `cls` a formula type, named `name`
    /// or `cls.__name__`. `name` may be a path, such as `"geo::Point"`, to put the type in a
    /// namespace. Formulas call it to construct instances, and its public classmethods and
    /// staticmethods are members of the type.
    #[pyo3(signature = (cls, name=None))]
    pub fn register(&mut self, py: Python<'_>, cls: &Bound<'_, PyType>, name: Option<String>) -> PyResult<()> {
        let name = match name {
            Some(name) => name,
            None => cls.name()?.to_string(),
        };
        let path = formulas::parse_path(&name)
            .filter(|path| !path.is_empty() && path.iter().all(|segment| segment.as_ref() != "args"))
            .ok_or_else(|| PyValueError::new_err(format!("`{name}` cannot name a formula type: each segment must be an identifier, and not a keyword or a built-in type")))?;
        let (constructor, resolver, static_methods) = crate::objects::class_type(py, cls, &path)?;
        // `register_runtime` takes the engine by value: lend it a placeholder meanwhile.
        let engine = std::mem::replace(&mut self.inner, formulas::Engine::new(None));
        match engine.register_runtime(path.clone(), constructor, resolver, Arc::default(), static_methods) {
            Ok(engine) => {
                self.inner = engine;
                crate::objects::remember(cls, path);
                Ok(())
            }
            Err(engine) => {
                self.inner = engine;
                Err(PyValueError::new_err(format!("A type named `{name}` is already registered")))
            }
        }
    }

    /// `add_global(path, value)`: binds `value` to the global `path`, such as `"geo::origin"`,
    /// creating its namespace if needed. A path of one name binds a global of the root
    /// namespace. Formulas read it as `geo::origin`.
    pub fn add_global(&mut self, py: Python<'_>, path: &str, value: Py<PyAny>) -> PyResult<()> {
        let invalid = || PyValueError::new_err(format!("`{path}` cannot name a global: each segment must be an identifier"));
        let segments = formulas::parse_path(path).ok_or_else(invalid)?;
        let (name, namespace) = segments.split_last().ok_or_else(invalid)?;
        let namespace = namespace.iter().map(|segment| segment.as_ref()).collect::<Vec<_>>();
        let value = crate::values::py_to_ev(py, value)?;
        self.inner.add_global(&namespace, name, value).map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// `eval(expr, env=None, **vars)`: `expr` is a `str` or a compiled `Expr`;
    /// `env` is an `Env` or a dict; keyword arguments are added in a child scope.
    /// 
    /// If `expr`is a str, it is compiled as a full formula.
    /// 
    /// If `allow_alloc` is `False`, the evaluation forbids allocations (other than those required to process the formula and environment).
    #[pyo3(signature = (expr, env=None, allow_alloc=true, **vars))]
    pub fn eval(
        &mut self,
        py: Python<'_>,
        expr: &Bound<'_, PyAny>,
        env: Option<&Bound<'_, PyAny>>,
        allow_alloc: bool,
        vars: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let mut scope = Env::coerce(py, env)?;
        if let Some(vars) = vars {
            if !vars.is_empty() {
                scope = Py::new(py, Env::child_of(py, scope, vars)?)?;
            }
        }
        let arena = Arena::new();
        let env = scope.get().materialize(py, &arena);
        let result = if let Ok(source) = expr.extract::<&str>() {
            let expr = formulas::compile_expr(source)
                .map_err(|err| to_py_err(py, err))?;
            self.inner.evalexpr(&expr, env)
        } else {
            let expr = expr.cast::<Expr>()?;
            if allow_alloc {
                self.inner.evalexpr(&expr.borrow().compiled, env)
            } else {
                self.inner.evalexpr_noalloc(&expr.borrow().compiled, env)
            }
        };
        ev_to_py(py, result.map_err(|err| to_py_err(py, err))?)
    }

    /// `fmt(expr, env=None, **vars)`: `expr` is a `str` or a compiled `Expr`;
    /// `env` is an `Env` or a dict; keyword arguments are added in a child scope.
    /// 
    /// If `allow_alloc` is `False`, the evaluation forbids allocations (other than those required to process the formula and environment).
    #[pyo3(signature = (expr, env=None, allow_alloc=true, **vars))]
    pub fn fmt(
        &mut self,
        py: Python<'_>,
        expr: &Bound<'_, PyAny>,
        env: Option<&Bound<'_, PyAny>>,
        allow_alloc: bool,
        vars: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<String> {
        let mut scope = Env::coerce(py, env)?;
        if let Some(vars) = vars {
            if !vars.is_empty() {
                scope = Py::new(py, Env::child_of(py, scope, vars)?)?;
            }
        }
        let arena = Arena::new();
        let env = scope.get().materialize(py, &arena);
        let result = if let Ok(source) = expr.extract::<&str>() {
            let expr = formulas::compile_fmt(source)
                .map_err(|err| to_py_err(py, err))?;
            self.inner.evalexpr(&expr, env)
        } else {
            let expr = expr.cast::<Expr>()?;
            if allow_alloc {
                self.inner.evalexpr(&expr.borrow().compiled, env)
            } else {
                self.inner.evalexpr_noalloc(&expr.borrow().compiled, env)
            }
        }.map_err(|err| to_py_err(py, err))?;
        Ok(result.display_raw())
    }
}
