use pyo3::prelude::*;

#[pyclass]
pub struct Expr {
    #[pyo3(get)]
    source: String,
    pub(crate) compiled: formulas::Expr,
}

#[pymethods]
impl Expr {
    #[staticmethod]
    pub fn compile_expr(source: String) -> PyResult<Self> {
        match formulas::compile_expr(&source) {
            Ok(compiled) => Ok(Self { source, compiled }),
            Err(err) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("{:?}", err))),
        }
    }
    #[staticmethod]
    pub fn compile_fmt(source: String) -> PyResult<Self> {
        match formulas::compile_fmt(&source) {
            Ok(compiled) => Ok(Self { source, compiled }),
            Err(err) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("{:?}", err))),
        }
    }

    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.source.clone())
    }

    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.compiled.to_string())
    }

}