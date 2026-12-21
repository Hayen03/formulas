use pyo3::{exceptions::PyValueError, prelude::*};

use crate::{env::{Env, EnvInner}, expr::Expr, values::ev_to_py};

#[pyclass]
pub struct Engine {
    inner: formulas::FormulaEngine,
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (seed, globals=None, max_steps=None, max_mem=None, max_rec=None))]
    pub fn new(py: Python<'_>, seed: Option<u64>, globals: Option<&Env>, max_steps: Option<u64>, max_mem: Option<usize>, max_rec: Option<usize>) -> Self {
        let mut inner = formulas::FormulaEngine::new(seed);

        if let Some(globals) = globals {
            inner = inner.with_globals(match &globals.inner {
                EnvInner::Static(env) => env.bind(py).borrow().inner.clone(),
                EnvInner::Owned { inner} => inner.bind(py).borrow().inner.clone(),
            });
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

        Self { inner }
    }

    #[pyo3(signature = (expr, env))]
    pub fn evaluate<'py>(&mut self, py: Python<'py>, expr: Py<Expr>, env: Py<Env>) -> PyResult<Py<PyAny>> {
        let env_ref = match &env.borrow(py).inner {
            EnvInner::Static(renv) => renv.bind(py).borrow().inner,
            EnvInner::Owned { inner, .. } => &inner.bind(py).borrow().inner,
        };
        let result = self.inner.evalexpr(&expr.bind(py).borrow().compiled, env_ref)
            .map_err(|err| PyValueError::new_err(format!("{:#}", err)))?;
        ev_to_py(py, result)
    }
}