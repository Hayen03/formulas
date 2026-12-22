use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use typed_arena::Arena;

use crate::{env::Env, expr::Expr, values::ev_to_py};

#[pyclass]
pub struct Engine {
    inner: formulas::FormulaEngine,
}

#[pymethods]
impl Engine {
    /// `globals` may be an `Env` or a dict. It is placed in front of the built-ins
    /// unless `builtins=False`.
    #[new]
    #[pyo3(signature = (seed=None, *, globals=None, builtins=true, max_steps=None, max_mem=None, max_rec=None))]
    pub fn new(
        py: Python<'_>,
        seed: Option<u64>,
        globals: Option<&Bound<'_, PyAny>>,
        builtins: bool,
        max_steps: Option<u64>,
        max_mem: Option<usize>,
        max_rec: Option<usize>,
    ) -> PyResult<Self> {
        let mut inner = formulas::FormulaEngine::new(seed);
        if globals.is_some() || !builtins {
            let user = Env::coerce(py, globals)?;
            let globals = if builtins {
                let arena = Arena::new();
                let user = user.get().materialize(py, &arena);
                user.clone().with_parent(&formulas::builtins::GLOBAL_ENV).solidified()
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
        Ok(Self { inner })
    }

    /// `eval(expr, env=None, **vars)`: `expr` is a `str` or a compiled `Expr`;
    /// `env` is an `Env` or a dict; keyword arguments are added in a child scope.
    /// 
    /// If `expr`is a str, it is compiled as a full formula.
    #[pyo3(signature = (expr, env=None, **vars))]
    pub fn eval(
        &mut self,
        py: Python<'_>,
        expr: &Bound<'_, PyAny>,
        env: Option<&Bound<'_, PyAny>>,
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
                .map_err(|err| PyValueError::new_err(format!("{err:#}")))?;
            self.inner.evalexpr(&expr, env)
        } else {
            let expr = expr.cast::<Expr>()?;
            self.inner.evalexpr(&expr.borrow().compiled, env)
        };
        ev_to_py(py, result.map_err(|err| PyValueError::new_err(format!("{err:#}")))?)
    }

    /// `fmt(expr, env=None, **vars)`: `expr` is a `str` or a compiled `Expr`;
    /// `env` is an `Env` or a dict; keyword arguments are added in a child scope.
    /// 
    /// 
    #[pyo3(signature = (expr, env=None, **vars))]
    pub fn fmt(
        &mut self,
        py: Python<'_>,
        expr: &Bound<'_, PyAny>,
        env: Option<&Bound<'_, PyAny>>,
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
                .map_err(|err| PyValueError::new_err(format!("{err:#}")))?;
            self.inner.evalexpr(&expr, env)
        } else {
            let expr = expr.cast::<Expr>()?;
            self.inner.evalexpr(&expr.borrow().compiled, env)
        }.map_err(|err| PyValueError::new_err(format!("{err:#}")))?;
        Ok(result.display_raw())
    }
}
