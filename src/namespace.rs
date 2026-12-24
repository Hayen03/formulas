//! Namespaces: paths of identifiers, written `a::b::c` in formulas.
//!
//! Engine globals and object types live in namespaces. The root namespace is empty: it holds
//! the built-ins and the bindings given to [`Engine::with_globals`](crate::Engine::with_globals).
//! Local bindings live in no namespace.

use std::fmt::{self, Display};
use std::sync::{Arc, LazyLock};

/// One segment of a path. A valid identifier ([`is_identifier`](crate::is_identifier)).
pub type NamespaceId = Arc<str>;

/// The segments of a path, outermost first: a namespace, or an item in one, such as
/// `["geo", "Point"]` for `geo::Point`. The root namespace is empty.
pub type Namespace = Arc<[NamespaceId]>;

static ROOT: LazyLock<Namespace> = LazyLock::new(|| Arc::from(Vec::new()));

/// Returns the root namespace, shared.
pub fn root() -> Namespace {
    ROOT.clone()
}

pub fn namespace_eq(a: &Namespace, b: &Namespace) -> bool {
    a.as_ref() == b.as_ref()
}

pub fn namespace_eq_static(a: &Namespace, b: &[&str]) -> bool {
    for (a, b) in a.iter().zip(b.iter()) {
        if a.as_ref() != *b {
            return false;
        }
    }
    a.len() == b.len()
}

/// Displays a path as written in formulas, segments joined by `::`.
#[derive(Clone, Copy, Debug)]
pub struct PathDisplay<'a>(pub &'a [NamespaceId]);

impl Display for PathDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, segment) in self.0.iter().enumerate() {
            if index > 0 {
                f.write_str("::")?;
            }
            f.write_str(segment)?;
        }
        Ok(())
    }
}

/// Splits `a::b::c` into its segments. Returns `None` when a segment is not an identifier;
/// `""` gives the root namespace.
pub fn parse_path(text: &str) -> Option<Namespace> {
    if text.is_empty() {
        return Some(root());
    }
    text.split("::")
        .map(|segment| crate::is_identifier(segment).then(|| Arc::from(segment)))
        .collect::<Option<Vec<NamespaceId>>>()
        .map(Arc::from)
}

/// Builds a namespace from static segments.
pub(crate) fn from_static(segments: &[&str]) -> Namespace {
    if segments.is_empty() {
        return root();
    }
    segments.iter().map(|segment| Arc::from(*segment)).collect()
}

