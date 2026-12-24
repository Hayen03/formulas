mod expr;
mod values;
mod env;
mod engine;
mod errors;
mod objects;

use pyo3::prelude::*;

#[pymodule]
mod pyformulas {
    #[pymodule_export]
    pub use crate::expr::Expr;
    #[pymodule_export]
    pub use crate::values::{Type, Function, Object, Char};
    #[pymodule_export]
    pub use crate::env::Env;
    #[pymodule_export]
    pub use crate::engine::Engine;

    #[pymodule_init]
    fn init(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        crate::errors::register(module)
    }
}