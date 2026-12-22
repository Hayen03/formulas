use pyo3::prelude::*;

use crate::errors::to_py_err;

#[pyclass]
pub struct Expr {
    #[pyo3(get)]
    source: String,
    pub(crate) compiled: formulas::Expr,
}

#[pymethods]
impl Expr {
    #[staticmethod]
    pub fn compile_expr(py: Python<'_>, source: String) -> PyResult<Self> {
        match formulas::compile_expr(&source) {
            Ok(compiled) => Ok(Self { source, compiled }),
            Err(err) => Err(to_py_err(py, err)),
        }
    }
    #[staticmethod]
    pub fn compile_fmt(py: Python<'_>, source: String) -> PyResult<Self> {
        match formulas::compile_fmt(&source) {
            Ok(compiled) => Ok(Self { source, compiled }),
            Err(err) => Err(to_py_err(py, err)),
        }
    }

    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.source.clone())
    }

    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.compiled.to_string())
    }

}