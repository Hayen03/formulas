use indexmap::{IndexMap, IndexSet};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
use std::sync::LazyLock;

use crate::builtins::GLOBAL_ENV;
use crate::err::{Error, Result, bail};
use crate::utils::is_identifier;
use crate::values::EvalValue;

/// Origin of the binding selected by environment lookup, independent of its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingOrigin {
    /// Defined by the formula or by the environment the host passed to the evaluation.
    Local,
    /// One of the engine's globals: built-ins or values set with [`FormulaEngine::with_globals`].
    /// Closures do not capture these; they are looked up when the closure runs.
    EngineGlobal,
}

/// The value map shared by every environment created empty. 
static EMPTY_VARS: LazyLock<Arc<IndexMap<Arc<str>, EvalValue>>> = LazyLock::new(|| Arc::new(IndexMap::new()));
/// The origin map shared by every environment created empty.
static EMPTY_ORIGINS: LazyLock<Arc<IndexMap<Arc<str>, BindingOrigin>>> = LazyLock::new(|| Arc::new(IndexMap::new()));

/// Number of parents an environment holds without allocating. Evaluating a user function
/// needs three (captures, globals, caller); a `let` frame needs one.
const INLINE_PARENTS: usize = 4;

/// The parents of an [`Env`], in lookup order. The first [`INLINE_PARENTS`] are stored inline;
/// only more than that allocates.
///
/// A hand-written list rather than a `SmallVec`: `SmallVec<[&'a Env<'a>; N]>` names its item
/// through an associated type, which makes `Env<'a>` invariant in `'a`. The engine relies on
/// covariance to use an `Env<'static>` where a shorter-lived one is expected.
#[derive(Clone, Debug, Default)]
struct Parents<'a> {
    len: usize,
    inline: [Option<&'a Env<'a>>; INLINE_PARENTS],
    spill: Vec<&'a Env<'a>>,
}

impl<'a> Parents<'a> {
    fn from_slice(parents: &[&'a Env<'a>]) -> Self {
        let mut result = Self::default();
        for parent in parents {
            result.push(parent);
        }
        result
    }

    fn push(&mut self, parent: &'a Env<'a>) {
        if self.len < INLINE_PARENTS {
            self.inline[self.len] = Some(parent);
            self.len += 1;
        } else {
            self.spill.push(parent);
        }
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn iter(&self) -> impl DoubleEndedIterator<Item = &'a Env<'a>> + '_ {
        self.inline[..self.len]
            .iter()
            .map(|parent| parent.expect("inline parents are filled in order"))
            .chain(self.spill.iter().copied())
    }
}

/// Stores named values exposed to formula evaluation.
///
/// Cloning an environment and adding up to four parents never allocates, and neither does
/// binding one name in a stack frame on top of it: this is what lets `let` bindings and
/// function parameters work in allocation-free evaluation.
#[derive(Clone, Debug)]
pub struct Env<'a> {
    /// Enclosing scopes, searched in order after this one's own bindings. Borrowed, so a child
    /// scope is cheap to create and drop.
    parent: Parents<'a>,
    /// A single binding searched before `vars`: the one a `let` or a function parameter adds.
    /// The name is borrowed from the formula, so creating the binding never allocates.
    local: Option<(&'a str, EvalValue)>,
    /// This scope's own bindings. Shared, so cloning an environment does not copy them.
    pub vars: Arc<IndexMap<Arc<str>, EvalValue>>,
    /// Origins of direct global bindings. An absent entry means a local binding.
    origins: Arc<IndexMap<Arc<str>, BindingOrigin>>,
}

impl std::default::Default for Env<'_> {
    fn default() -> Self {
        Self {
            parent: Parents::default(),
            local: None,
            vars: EMPTY_VARS.clone(),
            origins: EMPTY_ORIGINS.clone(),
        }
    }
}

impl<'a> Env<'a> {
    /// Creates an empty formula environment.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a scope holding the single binding `name = value` on top of `parent`.
    /// Never allocates: the name is borrowed and the parent is referenced.
    ///
    /// `name` must be a valid identifier; callers pass names from parsed binding patterns.
    pub(crate) fn frame(parent: &'a Env<'a>, name: &'a str, value: EvalValue) -> Env<'a> {
        let mut frame = Env::new();
        frame.parent.push(parent);
        frame.local = Some((name, value));
        frame
    }

    /// Creates an environment by cloning an existing map of evaluated values.
    /// Returns an error if any of the keys are not valid identifiers.
    pub fn from_index_map(values: &IndexMap<Arc<str>, EvalValue>) -> Result<Env<'static>> {
        Ok(Env {
            parent: Parents::default(),
            local: None,
            vars: Arc::from(
                values
                    .iter()
                    .map(|(key, value)| {
                        if !is_identifier(key) {
                            Err(Error::InvalidIdentifier { value: key.to_string() })
                        } else {
                            Ok((key.clone(), value.clone()))
                        }
                    })
                    .collect::<Result<IndexMap<_, _>>>()?,
            ),
            origins: EMPTY_ORIGINS.clone(),
        })
    }

    /// Like [`from_arc`](Self::from_arc), without checking the names: for maps whose names
    /// are already known to be identifiers, such as closure captures. Never allocates.
    pub(crate) fn from_arc_unchecked(values: Arc<IndexMap<Arc<str>, EvalValue>>) -> Env<'static> {
        let mut env = Env::new();
        env.vars = values;
        env
    }

    /// Creates an owned environment that shares an existing immutable value map.
    pub fn from_arc(values: Arc<IndexMap<Arc<str>, EvalValue>>) -> Result<Env<'static>> {
        if let Some(key) = values.keys().find(|key| !is_identifier(key)) {
            return Err(Error::InvalidIdentifier { value: key.to_string() });
        }
        Ok(Env {
            parent: Parents::default(),
            local: None,
            vars: values,
            origins: EMPTY_ORIGINS.clone(),
        })
    }

    /// Takes an owned snapshot and marks every visible binding as an engine global.
    /// This is done once when installing globals, including names inherited from parents.
    pub(crate) fn into_engine_globals(self) -> Env<'static> {
        let mut globals = self.solidified();
        globals.origins = Arc::new(
            globals
                .vars
                .keys()
                .map(|name| (name.clone(), BindingOrigin::EngineGlobal))
                .collect(),
        );
        globals
    }
    /// Creates a local binding, replacing any existing binding even when the value is equal.
    pub fn insert(&mut self, key: impl Into<Arc<str>>, value: EvalValue) -> Result<()> {
        let key: Arc<str> = key.into();
        if !is_identifier(&key) {
            return Err(Error::InvalidIdentifier { value: key.to_string() });
        }
        if self.local.as_ref().is_some_and(|(name, _)| *name == key.as_ref()) {
            self.local = None;
        }
        let inner = Arc::make_mut(&mut self.vars);
        inner.insert(key.clone(), value);
        Arc::make_mut(&mut self.origins).shift_remove(key.as_ref());
        Ok(())
    }

    /// Extends this environment with values from another environment.
    pub fn extend(&mut self, values: &IndexMap<Arc<str>, EvalValue>) -> Result<()> {
        let inner = Arc::make_mut(&mut self.vars);
        let origins = Arc::make_mut(&mut self.origins);
        // Validate all keys before inserting any values.
        for key in values.keys() {
            if !is_identifier(key) {
                return Err(Error::InvalidIdentifier { value: key.to_string() });
            }
        }
        for (key, value) in values {
            inner.insert(key.clone(), value.clone());
            origins.shift_remove(key.as_ref());
        }
        if self.local.as_ref().is_some_and(|(name, _)| values.contains_key(*name)) {
            self.local = None;
        }
        Ok(())
    }

    /// Returns the value bound to `key`, or `None` when the name is undefined.
    pub fn get(&self, key: &str) -> Option<&EvalValue> {
        self.get_binding(key).map(|(value, _)| value)
    }

    /// Resolves the value and its origin together using the same lookup precedence.
    pub(crate) fn get_binding(&self, key: &str) -> Option<(&EvalValue, BindingOrigin)> {
        if let Some((name, value)) = &self.local {
            if *name == key {
                return Some((value, BindingOrigin::Local));
            }
        }
        if let Some(value) = self.vars.get(key) {
            let origin = self
                .origins
                .get(key)
                .copied()
                .unwrap_or(BindingOrigin::Local);
            Some((value, origin))
        } else {
            self.parent
                .iter()
                .find_map(|parent| parent.get_binding(key))
        }
    }

    /// Lists visible names for an unknown-variable diagnostic.
    pub(crate) fn visible_names_for_error(&self) -> String {
        let solidified = self.visible_names_for_error_inner();
        let total = solidified.len();
        let mut names = solidified.iter()
            .take(24)
            .map(|name| format!("`{name}`"))
            .collect::<Vec<_>>();
        if total > names.len() {
            names.push(format!("… and {} more", total - names.len()));
        }
        if names.is_empty() {
            "none".to_owned()
        } else {
            names.join(", ")
        }
    }
    /// Collects every name visible from this scope (its own and its parents'), skipping the
    /// built-in global table so that "unknown variable" errors list the names the user defined.
    pub(crate) fn visible_names_for_error_inner(&self) -> HashSet<String> {
        let mut set = HashSet::new();
        if let Some((name, _)) = &self.local {
            set.insert(name.to_string());
        }
        if !Arc::ptr_eq(&self.vars, &GLOBAL_ENV.vars) {
            for key in self.vars.keys() {
                set.insert(key.to_string());
            }
        }
        for parent in self.parent.iter() {
            set.extend(parent.visible_names_for_error_inner());
        }
        set
    }

    /// Returns a cloned environment extended with `other`.
    ///
    /// Bindings from `other` override names already present in `self`.
    pub fn merged<'b: 'a>(&'a self, other: &'b Env<'a>) -> Env<'a> {
        let mut merged = Env::new();
        merged.parent = Parents::from_slice(&[other, self]);
        merged
    }

    /// Returns a new environment with all parent environments merged together
    pub fn merge(parents: &[&'a Env<'a>]) -> Env<'a> {
        let mut merged = Env::new();
        for parent in parents.iter().rev() {
            merged.parent.push(parent);
        }
        merged
    }

    /// Add a parent environment to the chain of lookups. This is useful for temporary overrides without cloning the entire environment.
    ///
    pub fn with_parent<'b>(mut self, other: &'b Env<'b>) -> Env<'a>
    where
        'b: 'a,
    {
        self.parent.push(other);
        self
    }
    /// Flattens parent environments while preserving each visible binding's origin.
    pub fn solidified(&self) -> Env<'static> {
        let own = Env {
            parent: Parents::default(),
            local: None,
            vars: self.vars.clone(),
            origins: self.origins.clone(),
        };
        let mut solidified = if self.parent.is_empty() {
            own
        } else {
            let mut solidified = Env::new();
            for parent in self.parent.iter().rev() {
                solidified = solidified.expand(parent.solidified());
            }
            solidified.expand(own)
        };
        if let Some((name, value)) = &self.local {
            // can discard the result as frame names are valid identifiers.
            let _ = solidified.insert(*name, value.clone());
        }
        solidified
    }

    /// Merges another environment into this one, overriding existing bindings with those from the other environment.
    pub fn expand<'b: 'a>(mut self, other: Env<'b>) -> Env<'a> {
        let mut parents = Parents::default();
        for parent in other.parent.iter().chain(self.parent.iter()) {
            parents.push(parent);
        }
        self.parent = parents;
        let inner = Arc::make_mut(&mut self.vars);
        let origins = Arc::make_mut(&mut self.origins);
        for (key, value) in other.vars.iter() {
            inner.insert(key.clone(), value.clone());
            if let Some(origin) = other.origins.get(key.as_ref()) {
                origins.insert(key.clone(), *origin);
            } else {
                origins.shift_remove(key.as_ref());
            }
        }
        self
    }

    pub fn iter(&self) -> EnvIterator<'_> {
        // Only used on the engine globals, which have no frame binding: `local` is not listed.
        let mut sources = vec![self.vars.iter()];
        for parent in self.parent.iter() {
            sources.push(parent.vars.iter());
        }
        EnvIterator {
            visited: BTreeSet::new(),
            sources,
        }
    }
}

pub struct EnvIterator<'a> {
    visited: BTreeSet<&'a str>,
    sources: Vec<indexmap::map::Iter<'a, Arc<str>, EvalValue>>,
}

impl<'a> Iterator for EnvIterator<'a> {
    type Item = (&'a Arc<str>, &'a EvalValue);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.sources.is_empty() {
                return None;
            }
            let current = &mut self.sources[0];
            if let Some((key, value)) = current.next() {
                if self.visited.insert(key.as_ref()) {
                    return Some((key, value));
                }
            } else {
                self.sources.remove(0);
            }
        }
    }
}

/// A binding pattern used by `let`, function parameters, and comprehensions.
/// The joker `_` is an ignore pattern: it consumes a value without binding a name.
/// A list may contain one `*name` or joker `*_` rest capture at each nesting level.
/// Untagged serialization keeps existing name-only saved formulas compatible.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "BindingPatternRepr", into = "BindingPatternRepr")]
pub enum BindingPattern {
    /// `_`: matches any value and binds nothing.
    Joker,
    /// `*_` inside a list pattern: skips any number of elements without binding them.
    RestJoker,
    /// A plain name: binds the whole value.
    Name(String),
    /// `[a, b, *rest]`: destructures a list, matching each element against a sub-pattern.
    List(Vec<BindingPattern>),
    /// `*name` inside a list pattern: binds the elements not matched by the others, as a list.
    Rest { rest: String },
}

/// Serialized form of [`BindingPattern`]: a plain string for a name, a list for a list
/// pattern and `{"rest": name}` for a rest capture. Jokers are stored as the names `_` and
/// `*_`, which keeps older saves (from before jokers existed) readable.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum BindingPatternRepr {
    Name(String),
    List(Vec<BindingPattern>),
    Rest{rest: String }
}

/// Restores jokers from their serialized names `_` and `*_`.
impl From<BindingPatternRepr> for BindingPattern {
    fn from(repr: BindingPatternRepr) -> Self {
        match repr {
            BindingPatternRepr::Name(name) if name == "_" => Self::Joker,
            BindingPatternRepr::Name(name) => Self::from(name),
            BindingPatternRepr::List(items) => Self::List(items),
            BindingPatternRepr::Rest { rest } if rest == "_" => Self::RestJoker,
            BindingPatternRepr::Rest { rest } => Self::Rest { rest },
        }
    }
}
/// Stores jokers under their source names `_` and `*_`.
impl From<BindingPattern> for BindingPatternRepr {
    fn from(pattern: BindingPattern) -> Self {
        match pattern {
            BindingPattern::Name(name) => Self::Name(name),
            BindingPattern::List(items) => Self::List(items),
            BindingPattern::Rest { rest } => Self::Rest { rest },
            BindingPattern::Joker => Self::Name("_".to_string()),
            BindingPattern::RestJoker => Self::Rest { rest: "_".to_string() },
        }
    }
}

/// Parses a single name: `_` is the joker, `*_` the rest joker, anything else a name.
impl From<&str> for BindingPattern {
    fn from(name: &str) -> Self {
        if name == "_" {
            return Self::Joker;
        }
        if name == "*_" {
            return Self::RestJoker;
        }
        Self::Name(name.to_owned())
    }
}
/// Same as `From<&str>`, without copying the name.
impl From<String> for BindingPattern {
    fn from(name: String) -> Self {
        if name == "_" {
            return Self::Joker;
        }
        if name == "*_" {
            return Self::RestJoker;
        }
        Self::Name(name)
    }
}
/// Same as `From<&str>`.
impl From<Arc<str>> for BindingPattern {
    fn from(name: Arc<str>) -> Self {
        if name.as_ref() == "_" {
            return Self::Joker;
        }
        if name.as_ref() == "*_" {
            return Self::RestJoker;
        }
        Self::Name(name.to_string())
    }
}
/// Writes the pattern as formula source, e.g. `[first, *rest]`.
impl std::fmt::Display for BindingPattern {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Name(name) => write!(f, "{name}"),
            Self::List(items) => write!(f, "[{}]", format_patterns(items)),
            Self::Rest { rest } => write!(f, "*{rest}"),
            Self::Joker => write!(f, "_"),
            Self::RestJoker => write!(f, "*_"),
        }
    }
}
/// Joins patterns with `", "`, as in a parameter list or a list pattern.
pub(crate) fn format_patterns(patterns: &[BindingPattern]) -> String {
    patterns
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}
impl BindingPattern {
    /// Adds every name this pattern binds to `names` (jokers bind none). Used to work out which
    /// variables a closure must not capture because its parameters shadow them.
    pub(crate) fn collect_names(&self, names: &mut IndexSet<Arc<str>>) {
        match self {
            Self::Name(name) | Self::Rest { rest: name } if name != "_" => {
                names.insert(name.as_str().into());
            }
            Self::List(items) => {
                for item in items {
                    item.collect_names(names);
                }
            }
            Self::Joker | Self::Name { .. } => {
                // Joker does not bind any name
            }
            Self::RestJoker | Self::Rest { .. } => {
                // RestJoker does not bind any name
            }
        }
    }

    /// Matches `value` against this pattern and inserts the resulting bindings into `env`.
    ///
    /// A list pattern requires a list with exactly as many elements as it has sub-patterns, or
    /// at least as many when it contains a rest capture, which then receives the elements in
    /// between (possibly none).
    ///
    /// # Errors
    ///
    /// Fails when a list pattern meets a non-list or a list of the wrong length, when a list
    /// pattern has more than one rest capture, or when a rest capture appears outside a list.
    /// Bindings made before the failure stay in `env`.
    /// Checks that `value` matches the list pattern `self` (whose elements are `patterns`)
    /// and returns how many elements its rest capture takes (0 without one).
    pub(crate) fn list_extra(&self, patterns: &[BindingPattern], value: &EvalValue) -> Result<usize> {
        let EvalValue::Array(values) = value else {
            bail!(Type,
                "Pattern {self} requires a list, got {}",
                value.diagnostic()
            );
        };
        let rest_count = patterns.iter()
            .filter(|pattern| matches!(pattern, Self::Rest { .. }) || matches!(pattern, Self::RestJoker))
            .count();
        if rest_count > 1 {
            bail!(InvalidArgument, "A list pattern can contain only one rest capture");
        }
        let required = patterns.len() - rest_count;
        if values.len() < required || (rest_count == 0 && values.len() != required) {
            bail!(InvalidArgument,
                "Pattern {self} requires {} {required} element(s), got {}",
                if rest_count == 1 { "at least" } else { "exactly" },
                values.len()
            );
        }
        Ok(values.len() - required)
    }

    pub(crate) fn bind(&self, value: EvalValue, env: &mut Env) -> Result<()> {
        match self {
            Self::Name(name) if name != "_" => {
                // can discard the result as we know the name is a valid identifier.
                let _ = env.insert(name.as_str(), value);
            }
            Self::List(patterns) => {
                let extra = self.list_extra(patterns, &value)?;
                let EvalValue::Array(values) = &value else {
                    unreachable!("list_extra accepts only lists")
                };
                let required = values.len() - extra;
                let mut index = 0;
                for pattern in patterns {
                    if let Self::RestJoker = pattern {
                        let end = index + values.len() - required;
                        index = end;
                        continue;
                    }
                    if let Self::Rest { rest: name } = pattern {
                        let end = index + values.len() - required;
                        if name != "_" {
                            // can discard the result as we know the name is a valid identifier.
                            let _ = env.insert(name.as_str(), EvalValue::Array(values[index..end].into()));
                        }
                        index = end;
                    } else {
                        pattern.bind(values[index].clone(), env)?;
                        index += 1;
                    }
                }
            }
            Self::Rest { .. } => {
                bail!(InvalidArgument, "A rest capture must belong to a list pattern");
            }
            Self::Joker | Self::Name { .. }=> {
                // Joker does not bind any value
            }
            Self::RestJoker => {
                bail!(InvalidArgument, "A rest joker must belong to a list pattern");
            }
        }
        Ok(())
    }
}
