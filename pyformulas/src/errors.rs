//! The exceptions raised for formula errors, and the conversions between them and
//! `formulas::Error`.
//!
//! Every formula error becomes a `FormulaError` (a `ValueError`, as the bindings raised
//! before these classes existed) or one of its subclasses, carrying the error's `kind`,
//! `message`, `context` and `data`.
//!
//! An exception raised by a Python function called from a formula is not converted: it
//! travels through the evaluation inside `formulas::Error::Host` and is raised again as
//! itself, so `except KeyError` around `engine.eval` catches a `KeyError` raised by a
//! wrapped function.

use pyo3::{create_exception, exceptions::PyValueError, prelude::*, types::PyList};

use crate::values::ev_to_py;

create_exception!(
    pyformulas,
    FormulaError,
    PyValueError,
    "A formula failed to compile or to evaluate."
);
create_exception!(
    pyformulas,
    FormulaSyntaxError,
    FormulaError,
    "A formula that cannot be parsed: a lexical or syntax error, or an unclosed `${...}`."
);
create_exception!(
    pyformulas,
    FormulaLimitError,
    FormulaError,
    "An evaluation stopped by a limit of the engine: steps, memory or call depth."
);
create_exception!(
    pyformulas,
    ForbiddenAllocationError,
    FormulaLimitError,
    "An evaluation that needed to allocate memory while allocations were forbidden."
);
create_exception!(
    pyformulas,
    FormulaUserError,
    FormulaError,
    "An error raised by the formula itself, with `error(...)`."
);

/// Converts a formula error into the Python exception to raise.
pub fn to_py_err(py: Python<'_>, error: formulas::Error) -> PyErr {
    if let formulas::Error::Host(host) = error.without_context() {
        if let Some(original) = host.downcast_ref::<PyErr>() {
            let original = original.clone_ref(py);
            add_formula_note(py, &original, &error);
            return original;
        }
    }
    match build(py, &error) {
        Ok(error) => error,
        // Building the exception failed (out of memory, interrupted): raise that instead.
        Err(failure) => failure,
    }
}

/// Wraps a Python exception so it can cross a formula evaluation unchanged.
pub fn from_py_err(error: PyErr) -> formulas::Error {
    formulas::Error::Host(formulas::err::HostError::new(error))
}

/// Selects the exception class from the innermost error.
fn new_err(source: &formulas::Error, message: String) -> PyErr {
    use formulas::Error as E;
    match source {
        E::Lexical { .. } | E::Syntax { .. } | E::UnclosedFormula => FormulaSyntaxError::new_err(message),
        E::ForbiddenAllocation(_) => ForbiddenAllocationError::new_err(message),
        E::StepLimit { .. }
        | E::AllocationLimit { .. }
        | E::AllocationFailed { .. }
        | E::RecursionLimit { .. } => FormulaLimitError::new_err(message),
        E::User(_) => FormulaUserError::new_err(message),
        _ => FormulaError::new_err(message),
    }
}

fn build(py: Python<'_>, error: &formulas::Error) -> PyResult<PyErr> {
    let source = error.without_context();
    let exception = new_err(source, format!("{error:#}"));
    let value = exception.value(py);

    // `to_dict` already describes the error the way formulas see it in `try`.
    let formulas::EvalValue::Object(dict) = error.to_dict() else {
        unreachable!("Error::to_dict returns a dictionary");
    };
    let field = |name: &str| {
        dict.get(&formulas::EvalKey(formulas::EvalValue::String(name.into())))
            .cloned()
            .unwrap_or(formulas::EvalValue::Null)
    };
    value.setattr("kind", ev_to_py(py, field("kind"))?)?;
    value.setattr("data", ev_to_py(py, field("data"))?)?;
    value.setattr("message", format!("{source:#}"))?;
    value.setattr("context", PyList::new(py, context(error))?)?;
    Ok(exception)
}

/// The context messages of `error`, outermost first.
fn context(error: &formulas::Error) -> Vec<String> {
    let mut messages = Vec::new();
    let mut current = error;
    while let formulas::Error::Context { message, source } = current {
        messages.push(message.clone());
        current = source;
    }
    messages
}

/// Records where in the formula a Python exception happened, as a note on the exception
/// (Python 3.11 and later; skipped on older versions).
fn add_formula_note(py: Python<'_>, exception: &PyErr, error: &formulas::Error) {
    let context = context(error);
    if context.is_empty() {
        return;
    }
    let value = exception.value(py);
    if value.hasattr("add_note").unwrap_or(false) {
        let note = format!("While evaluating a formula: {}", context.join(": "));
        // A failure to add the note must not hide the original exception.
        let _ = value.call_method1("add_note", (note,));
    }
}

/// Registers the exception classes in the module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add("FormulaError", py.get_type::<FormulaError>())?;
    module.add("FormulaSyntaxError", py.get_type::<FormulaSyntaxError>())?;
    module.add("FormulaLimitError", py.get_type::<FormulaLimitError>())?;
    module.add("ForbiddenAllocationError", py.get_type::<ForbiddenAllocationError>())?;
    module.add("FormulaUserError", py.get_type::<FormulaUserError>())?;
    Ok(())
}
