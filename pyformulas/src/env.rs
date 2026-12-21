use indexmap::IndexMap;
use pyo3::{exceptions::PyValueError, prelude::*, types::{PyDict}};
use std::sync::Arc;

#[pyclass]
#[derive(Clone)]
pub(crate) struct StaticEnv {
    pub(crate) inner: &'static formulas::Env<'static>,
}
#[pyclass]
#[derive(Clone)]
pub(crate) struct OwnedEnv {
    pub(crate) inner: formulas::Env<'static>,
}

#[derive(Clone)]
pub(crate) enum EnvInner {
    Static(Py<StaticEnv>),
    Owned{
        inner: Py<OwnedEnv>,
    },
}

#[pyclass]
#[derive(Clone)]
pub struct Env {
    pub(crate) inner: EnvInner,
}

#[pymethods]
impl Env {
    #[new]
    #[pyo3(signature = (**kwargs))]
    pub fn new<'py>(py: Python<'py>, kwargs: Option<&Bound<'py, PyDict>>) -> PyResult<Self> {
        let mut inner = formulas::Env::new();
        if let Some(kwargs) = kwargs {
            for (key, val) in kwargs.iter() {
                let key = key.extract::<String>()?;
                let key: Arc<str> = Arc::from(key);
                let val = crate::values::py_to_ev(py, val.unbind())?;
                inner.insert(key, val)
                    .map_err(|err| PyValueError::new_err(format!("{:#}", err)))?;
            }
        }
        let inner = EnvInner::Owned{
            inner: Py::new(py, OwnedEnv { inner })?,
        };
        Ok(Self{ inner })
    }

    #[pyo3(signature = (**kwargs))]
    pub fn add<'py>(&mut self, py: Python<'py>, kwargs: Option<&Bound<'py, PyDict>>) -> PyResult<()> {
        if let EnvInner::Owned{inner, ..} = &mut self.inner {
            if let Some(kwargs) = kwargs {
                let to_add = kwargs.iter().map(|(key, val)| {
                    let key = key.extract::<String>()?;
                    let key: Arc<str> = Arc::from(key);
                    let val = crate::values::py_to_ev(py, val.unbind())?;
                    Ok((key, val))
                }).collect::<Result<IndexMap<_, _>, PyErr>>()?;
                inner.bind(py).borrow_mut().inner.extend(&to_add).map_err(|err| PyValueError::new_err(format!("{:#}", err)))?;
            }
        } else {
            return Err(PyValueError::new_err("Cannot add to a static environment"));
        }
        Ok(())
    }

    /* TODO: find a way to properly implement `.with_parents` method
    #[pyo3(signature = (*args))]
    pub fn with_parents<'py>(&self, py: Python<'py>, args: &Bound<'py, PyTuple>) -> PyResult<Self> {
        if let Self::Owned{inner, parents} = self {
            let next_parents: Vec<Py<Env>> = args.iter()
                .map(|arg| {
                    // find a way to extract a Py<Env> from the argument
                    todo!()
                    //arg.extract::<Py<Env>>()
                })
                .collect::<Result<Vec<_>, CastError<'_, '_>>>()?;
            let mut new_env = inner.clone();
            let mut new_parents: Vec<Py<Env>> = parents.iter().cloned().collect();
            for parent in next_parents {
                let parent_ref: &Bound<'py, Env> = parent.bind(py);
                match parent_ref.get() {
                    Self::Static(env) => {
                        let reference: &'static formulas::Env = env.bind(py).borrow().inner;
                        let mut bind = new_env.bind(py);
                        let mut bind_mut = bind.borrow_mut();
                        bind_mut.inner = bind_mut.clone().inner.with_parent(reference);
                    },
                    Self::Owned{inner: _parent_inner, ..} => {
                        // find a way to add parents...
                        todo!();
                    },
                }
                
                new_parents.push(parent);
            }
            Ok(Self::Owned{
                inner: new_env,
                parents: new_parents,
            })
        } else {
            Err(PyValueError::new_err("Cannot create with_parents from a static environment"))
        }
    }
    */

    #[classattr]
    pub fn builtins(py: Python<'_>) -> Self {
        let inner = EnvInner::Static(Py::new(py, StaticEnv{ inner: &*formulas::builtins::GLOBAL_ENV }).unwrap());
        Self{ inner }
    }
}
