use crate::err::IdentifierError;
use indexmap::{IndexMap, IndexSet};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
use std::sync::LazyLock;

use crate::builtins::GLOBAL_ENV;
use crate::namespace::{Namespace, NamespaceId, namespace_eq_static};
use crate::err::{Result, bail};
use crate::utils::is_identifier;
use crate::values::Value;

/// The value map shared by every environment created empty. 
static EMPTY_VARS: LazyLock<Arc<IndexMap<Arc<str>, Value>>> = LazyLock::new(|| Arc::new(IndexMap::new()));

/// Number of parents an environment holds without allocating. Evaluating a user function
/// needs three (captures, globals, caller); a `let` frame needs one.
const INLINE_PARENTS: usize = 4;

/// The parents of an [`Env`], in lookup order. The first [`INLINE_PARENTS`] are stored
/// inline; more allocate.
///
/// A hand-written list: `SmallVec<[&'a Env<'a>; N]>` names its item through an associated
/// type, which makes `Env<'a>` invariant in `'a`. The engine relies on covariance to use an
/// `Env<'static>` where a shorter-lived one is expected.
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

/// Named values visible to a formula.
///
/// An environment holds its own bindings and refers to up to four parents without
/// allocating. Lookup searches its own bindings, then each parent in order. Cloning shares
/// the bindings, and binding one name in a stack frame on top of an environment is free of
/// allocation: `let` and function parameters rely on this in allocation-free evaluation.
///
/// An environment may put its own bindings in a namespace ([`with_namespace`](Self::with_namespace)).
/// Without one, they are free: plain names (`x`) read them. In the namespace `geo`, only the
/// path `geo::x` reads them. In the root namespace, `&[]`, both `x` and `::x` read them.
/// Local bindings, and the bindings of a free environment, shadow a namespace of the same
/// name: `geo::x` then needs the rooted path `::geo::x`.
///
/// ```
/// # use formulas::{Env, Value};
/// let mut env = Env::new();
/// env.insert("level", Value::Int(3))?;
/// assert_eq!(env.get("level"), Some(&Value::Int(3)));
/// # Ok::<(), formulas::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Env<'a> {
    /// Enclosing scopes, searched in order after this one's own bindings. Borrowed, so a
    /// child scope is cheap to create and drop.
    parent: Parents<'a>,
    /// A single binding searched before `vars`: the one a `let` or a function parameter
    /// adds. The name is borrowed from the formula, so creating the binding is free of
    /// allocation.
    local: Option<(&'a str, Value)>,
    /// This scope's own bindings. Shared, so cloning an environment shares them.
    pub vars: Arc<IndexMap<Arc<str>, Value>>,
    /// The namespace of this scope's own bindings: `None` when they are free.
    namespace: Option<Namespace>,
    /// Owned environments searched after this scope's own bindings and before `parent`: the
    /// other namespaces of a [`solidified`](Self::solidified) environment.
    owned: Option<Arc<[Env<'static>]>>,
    /// unresolved bit; is true when the environment contains unresolved values.
    /// Does not tell if a parent contains unresolved values.
    unresolved: bool,
}

impl std::default::Default for Env<'_> {
    fn default() -> Self {
        Self {
            parent: Parents::default(),
            local: None,
            vars: EMPTY_VARS.clone(),
            namespace: None,
            owned: None,
            unresolved: false,
        }
    }
}

/// The bindings of one namespace while an environment is flattened: each name with its value
/// and its position in lookup order.
type Group = (Option<Namespace>, IndexMap<Arc<str>, (Value, usize)>);

/// The bindings of the namespaces other than the root, by namespace, as
/// [`Env::into_engine_globals`] returns them.
pub(crate) type NamespacedBindings = Vec<(Namespace, IndexMap<Arc<str>, Value>)>;

impl<'a> Env<'a> {
    /// Creates an empty environment.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a scope holding the single binding `name = value` on top of `parent`, without
    /// allocating: the name is borrowed and the parent referenced.
    ///
    /// `name` must be a valid identifier; callers pass names from parsed binding patterns.
    pub(crate) fn frame(parent: &'a Env<'a>, name: &'a str, value: Value) -> Env<'a> {
        let mut frame = Env::new();
        frame.parent.push(parent);
        frame.unresolved = !value.is_resolved();
        frame.local = Some((name, value));
        frame
    }

    /// Creates an environment holding a copy of `values`.
    ///
    /// # Errors
    ///
    /// [`IdentifierError`] when a key is not a valid identifier
    /// (see [`is_identifier`](crate::is_identifier)).
    pub fn from_index_map(values: &IndexMap<Arc<str>, Value>) -> Result<Env<'static>, IdentifierError> {
        let unresolved = values.values().any(|value| !value.is_resolved());
        Ok(Env {
            parent: Parents::default(),
            local: None,
            vars: Arc::from(
                values
                    .iter()
                    .map(|(key, value)| {
                        if !is_identifier(key) {
                            Err(IdentifierError { name: key.clone() })
                        } else {
                            Ok((key.clone(), value.clone()))
                        }
                    })
                    .collect::<Result<IndexMap<_, _>, IdentifierError>>()?,
            ),
            namespace: None,
            owned: None,
            unresolved,
        })
    }

    /// Like [`from_arc`](Self::from_arc), without checking the names: for maps whose names
    /// are known identifiers, such as closure captures. Free of allocation.
    pub(crate) fn from_arc_unchecked(values: Arc<IndexMap<Arc<str>, Value>>) -> Env<'static> {
        let mut env = Env::new();
        env.unresolved = values.values().any(|value| !value.is_resolved());
        env.vars = values;
        env
    }

    /// Creates an environment that shares `values` without copying them.
    ///
    /// # Errors
    ///
    /// [`IdentifierError`] when a key is not a valid identifier
    /// (see [`is_identifier`](crate::is_identifier)).
    pub fn from_arc(values: Arc<IndexMap<Arc<str>, Value>>) -> Result<Env<'static>, IdentifierError> {
        if let Some(key) = values.keys().find(|key| !is_identifier(key)) {
            return Err(IdentifierError { name: key.clone() });
        }
        let unresolved = values.values().any(|value| !value.is_resolved());
        Ok(Env {
            parent: Parents::default(),
            local: None,
            vars: values,
            namespace: None,
            owned: None,
            unresolved,
        })
    }

    /// Puts this environment's own bindings in `namespace`, outermost segment first: only
    /// paths in that namespace read them. `&[]` is the root namespace, which plain names read
    /// too. Parents keep their own namespaces.
    ///
    /// # Errors
    ///
    /// [`IdentifierError`] when a segment is not a valid identifier
    /// (see [`is_identifier`](crate::is_identifier)).
    pub fn with_namespace(mut self, namespace: &[&str]) -> Result<Self, IdentifierError> {
        if let Some(segment) = namespace.iter().find(|segment| !is_identifier(segment)) {
            return Err(IdentifierError { name: (*segment).into() });
        }
        self.namespace = Some(crate::namespace::from_static(namespace));
        Ok(self)
    }

    /// Returns the namespace of this environment's own bindings, or `None` when they are free.
    pub fn namespace(&self) -> Option<&[NamespaceId]> {
        self.namespace.as_deref()
    }

    /// Whether plain names read this scope's own bindings: free ones, and those of the root
    /// namespace.
    fn reads_plain(&self) -> bool {
        self.namespace.as_ref().is_none_or(|namespace| namespace.is_empty())
    }

    /// Takes an owned snapshot of every visible binding, parents' included, for the engine
    /// globals. The bindings plain names read, free or in the root namespace, become the root
    /// namespace; the other namespaces are returned beside it, by namespace.
    pub(crate) fn into_engine_globals(self) -> (Env<'static>, NamespacedBindings) {
        if self.parent.is_empty() && self.owned.is_none() && self.local.is_none() && self.reads_plain() {
            // Shares the bindings, so `GLOBAL_ENV` stays recognizable in error messages.
            let mut root = Env::from_arc_unchecked(self.vars.clone());
            root.namespace = Some(crate::root());
            return (root, Vec::new());
        }
        let mut groups = Vec::new();
        self.collect(&mut 0, &mut groups);
        let mut plain: IndexMap<Arc<str>, (Value, usize)> = IndexMap::new();
        let mut namespaced = Vec::new();
        for (namespace, bindings) in groups {
            match namespace {
                Some(namespace) if !namespace.is_empty() => {
                    namespaced.push((namespace, bindings.into_iter().map(|(name, (value, _))| (name, value)).collect()));
                }
                _ => {
                    for (name, (value, order)) in bindings {
                        match plain.get(&name) {
                            Some((_, earlier)) if *earlier < order => {}
                            _ => {
                                plain.insert(name, (value, order));
                            }
                        }
                    }
                }
            }
        }
        plain.sort_by_cached_key(|_, (_, order)| *order);
        let mut root = Env::from_arc_unchecked(Arc::new(plain.into_iter().map(|(name, (value, _))| (name, value)).collect()));
        root.namespace = Some(crate::root());
        (root, namespaced)
    }
    /// Binds `key` to `value` in this environment, replacing any binding of the same name.
    ///
    /// # Errors
    ///
    /// [`IdentifierError`] when `key` is not a valid identifier
    /// (see [`is_identifier`](crate::is_identifier)).
    pub fn insert(&mut self, key: impl Into<Arc<str>>, value: Value) -> Result<(), IdentifierError> {
        let key: Arc<str> = key.into();
        if !is_identifier(&key) {
            return Err(IdentifierError { name: key.clone() });
        }
        if self.local.as_ref().is_some_and(|(name, _)| *name == key.as_ref()) {
            self.local = None;
        }
        self.unresolved = self.unresolved || !value.is_resolved();
        let inner = Arc::make_mut(&mut self.vars);
        inner.insert(key.clone(), value);
        Ok(())
    }

    /// Binds every entry of `values` in this environment, replacing bindings of the same
    /// names.
    ///
    /// # Errors
    ///
    /// [`IdentifierError`] when a key is not a valid identifier; the environment is
    /// then left unchanged.
    pub fn extend(&mut self, values: &IndexMap<Arc<str>, Value>) -> Result<(), IdentifierError> {
        let inner = Arc::make_mut(&mut self.vars);
        // Validate all keys before inserting any values.
        for key in values.keys() {
            if !is_identifier(key) {
                return Err(IdentifierError { name: key.clone() });
            }
        }
        for (key, value) in values {
            inner.insert(key.clone(), value.clone());
            self.unresolved = self.unresolved || !value.is_resolved();
        }
        if self.local.as_ref().is_some_and(|(name, _)| values.contains_key(*name)) {
            self.local = None;
        }
        Ok(())
    }

    /// Returns the value bound to the plain name `key`, searching this environment, then its
    /// parents. Free bindings and those of the root namespace answer; other namespaces are
    /// skipped.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.get_scoped(key).map(|(value, _)| value)
    }

    /// Like [`get`](Self::get), also telling whether the binding is free (`true`) or in the
    /// root namespace (`false`).
    pub(crate) fn get_scoped(&self, key: &str) -> Option<(&Value, bool)> {
        if self.reads_plain() {
            let free = self.namespace.is_none();
            if let Some((name, value)) = &self.local {
                if *name == key {
                    return Some((value, free));
                }
            }
            if let Some(value) = self.vars.get(key) {
                return Some((value, free));
            }
        }
        if let Some(found) = self.owned.iter().flat_map(|owned| owned.iter()).find_map(|owned| owned.get_scoped(key)) {
            return Some(found);
        }
        self.parent.iter().find_map(|parent| parent.get_scoped(key))
    }

    /// Returns the value bound to `name` in `namespace`, outermost segment first, searching
    /// this environment, then its parents. Only bindings in exactly that namespace answer:
    /// `&[]` reads the root namespace, as `::name` does.
    pub fn get_path(&self, namespace: &[NamespaceId], name: &str) -> Option<&Value> {
        if self.namespace.as_deref() == Some(namespace) {
            if let Some((local, value)) = &self.local {
                if *local == name {
                    return Some(value);
                }
            }
            if let Some(value) = self.vars.get(name) {
                return Some(value);
            }
        }
        if let Some(found) = self.owned.iter().flat_map(|owned| owned.iter()).find_map(|owned| owned.get_path(namespace, name)) {
            return Some(found);
        }
        self.parent.iter().find_map(|parent| parent.get_path(namespace, name))
    }

    /// Lists the visible names, for an unknown-variable error.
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
    /// Collects every name visible from this scope, its own and its parents', skipping the
    /// built-in globals, so that unknown-variable errors list the names the user defined.
    pub(crate) fn visible_names_for_error_inner(&self) -> HashSet<String> {
        let mut set = HashSet::new();
        if self.reads_plain() {
            if let Some((name, _)) = &self.local {
                set.insert(name.to_string());
            }
            if !Arc::ptr_eq(&self.vars, &GLOBAL_ENV.vars) {
                for key in self.vars.keys() {
                    set.insert(key.to_string());
                }
            }
        }
        for owned in self.owned.iter().flat_map(|owned| owned.iter()) {
            set.extend(owned.visible_names_for_error_inner());
        }
        for parent in self.parent.iter() {
            set.extend(parent.visible_names_for_error_inner());
        }
        set
    }

    /// Returns an empty environment whose parents are `other`, then `self`: names in `other`
    /// take precedence.
    pub fn merged<'b: 'a>(&'a self, other: &'b Env<'a>) -> Env<'a> {
        let mut merged = Env::new();
        merged.parent = Parents::from_slice(&[other, self]);
        merged
    }

    /// Returns an empty environment whose parents are `parents`, searched last to first:
    /// later environments take precedence.
    pub fn merge(parents: &[&'a Env<'a>]) -> Env<'a> {
        let mut merged = Env::new();
        for parent in parents.iter().rev() {
            merged.parent.push(parent);
        }
        merged
    }

    /// Adds `other` as the last parent: names missing from this environment and its other
    /// parents are looked up there. Used to put a fallback, such as
    /// [`GLOBAL_ENV`](crate::GLOBAL_ENV), under an environment without copying it.
    pub fn with_parent<'b>(mut self, other: &'b Env<'b>) -> Env<'a>
    where
        'b: 'a,
    {
        self.parent.push(other);
        self
    }
    /// Copies every visible binding into one owned environment without borrowed parents.
    ///
    /// Bindings of the same namespace merge into one environment, the first in lookup order
    /// winning. The result holds those of this environment's namespace; each other namespace
    /// becomes an owned parent, free bindings first, then the root namespace, then the others
    /// in lookup order. A root-namespace environment with free bindings visible gives the free
    /// ones instead, so that plain names keep finding the same bindings.
    pub fn solidified(&self) -> Env<'static> {
        if self.parent.is_empty() && self.owned.is_none() && self.local.is_none() {
            return Env {
                parent: Parents::default(),
                local: None,
                vars: self.vars.clone(),
                namespace: self.namespace.clone(),
                owned: None,
                unresolved: self.unresolved,
            };
        }
        let mut groups = Vec::new();
        self.collect(&mut 0, &mut groups);
        let free = groups.iter().position(|(namespace, _)| namespace.is_none());
        let root = groups.iter().position(|(namespace, _)| namespace.as_ref().is_some_and(|namespace| namespace.is_empty()));
        // A free binding hidden behind an earlier root binding of the same name stays hidden.
        if let (Some(free), Some(root)) = (free, root) {
            let hidden = groups[free]
                .1
                .iter()
                .filter(|(name, (_, order))| groups[root].1.get(*name).is_some_and(|(_, earlier)| earlier < order))
                .map(|(name, _)| name.clone())
                .collect::<Vec<_>>();
            for name in hidden {
                groups[free].1.shift_remove(&name);
            }
        }
        // `collect` puts this environment's own namespace first.
        let top = match (free, root) {
            (Some(free), Some(0)) if !groups[free].1.is_empty() => free,
            _ => 0,
        };
        let mut order = vec![top];
        for index in free.into_iter().chain(root).chain(0..groups.len()) {
            if !order.contains(&index) {
                order.push(index);
            }
        }
        let mut envs = order.into_iter().map(|index| {
            let (namespace, bindings) = std::mem::take(&mut groups[index]);
            let vars = bindings.into_iter().map(|(name, (value, _))| (name, value)).collect::<IndexMap<_, _>>();
            let mut env = Env::from_arc_unchecked(Arc::new(vars));
            env.namespace = namespace;
            env
        });
        let mut solidified = envs.next().expect("this environment's own namespace is collected");
        let owned = envs.collect::<Vec<_>>();
        if !owned.is_empty() {
            solidified.owned = Some(owned.into());
        }
        solidified
    }

    /// Gathers the bindings visible from this environment, by namespace, in lookup order:
    /// this environment's own namespace first.
    fn collect(&self, order: &mut usize, groups: &mut Vec<Group>) {
        let index = match groups.iter().position(|(namespace, _)| *namespace == self.namespace) {
            Some(index) => index,
            None => {
                groups.push((self.namespace.clone(), IndexMap::new()));
                groups.len() - 1
            }
        };
        let own = self.local.iter().map(|(name, value)| (Arc::<str>::from(*name), value)).chain(self.vars.iter().map(|(name, value)| (name.clone(), value)));
        for (name, value) in own {
            *order += 1;
            groups[index].1.entry(name).or_insert_with(|| (value.clone(), *order));
        }
        for owned in self.owned.iter().flat_map(|owned| owned.iter()) {
            owned.collect(order, groups);
        }
        for parent in self.parent.iter() {
            parent.collect(order, groups);
        }
    }

    /// Adds the bindings of `other` to this environment, replacing those of the same names,
    /// and puts `other`'s parents before this environment's own.
    ///
    /// When the two environments are in different namespaces, or either holds owned parents,
    /// the result is an empty free environment owning both, flattened, `other` first.
    pub fn expand<'b: 'a>(mut self, other: Env<'b>) -> Env<'a> {
        if self.namespace != other.namespace || self.owned.is_some() || other.owned.is_some() {
            let mut expanded = Env::new();
            expanded.owned = Some(Arc::from([other.solidified(), self.solidified()]));
            return expanded;
        }
        let mut parents = Parents::default();
        for parent in other.parent.iter().chain(self.parent.iter()) {
            parents.push(parent);
        }
        self.parent = parents;
        let inner = Arc::make_mut(&mut self.vars);
        for (key, value) in other.vars.iter() {
            inner.insert(key.clone(), value.clone());
        }
        self.unresolved = self.unresolved || other.unresolved;
        self
    }

    /// Iterates over the bindings of this environment and of its direct parents, in lookup
    /// order, each name once. Grandparents and a frame binding are left out; for every
    /// visible binding, iterate over [`solidified`](Self::solidified).
    pub fn iter(&self) -> EnvIterator<'_> {
        // Only used on the engine globals, which have no frame binding: `local` is not listed.
        // Only bindings plain names read are listed.
        let mut sources = Vec::new();
        for env in std::iter::once(self).chain(self.owned.iter().flat_map(|owned| owned.iter())).chain(self.parent.iter()) {
            if env.reads_plain() {
                sources.push(env.vars.iter());
            }
        }
        EnvIterator {
            visited: BTreeSet::new(),
            sources,
        }
    }

    /// Returns `false` when one of this environment's own bindings is unresolved (see
    /// [`Value::is_resolved`]). Parents are not checked. O(1).
    pub fn is_resolved(&self) -> bool {
        !self.unresolved
    }

    /// Returns a copy with each own binding passed through `restore`, parents kept.
    pub(crate) fn restore_with(&self, restore: &mut dyn FnMut(&Value) -> Result<Value>) -> Result<Env<'a>> {
        let mut vars = IndexMap::with_capacity(self.vars.len());
        for (name, value) in self.vars.iter() {
            vars.insert(name.clone(), restore(value)?);
        }
        let local = match &self.local {
            Some((name, value)) => Some((*name, restore(value)?)),
            None => None,
        };
        Ok(Env {
            parent: self.parent.clone(),
            local,
            vars: Arc::new(vars),
            namespace: self.namespace.clone(),
            owned: self.owned.clone(),
            unresolved: false,
        })
    }

    pub fn iter_all(&self) -> EnvIterator<'_> {
        let mut sources = Vec::new();
        for env in std::iter::once(self).chain(self.owned.iter().flat_map(|owned| owned.iter())).chain(self.parent.iter()) {
            sources.push(env.vars.iter());
        }
        EnvIterator {
            visited: BTreeSet::new(),
            sources,
        }
    }

    pub fn iter_namespace(&self, namespace: &[&str]) -> EnvIterator<'_> {
        let mut sources = Vec::new();
        for env in std::iter::once(self).chain(self.owned.iter().flat_map(|owned| owned.iter())).chain(self.parent.iter()) {
            if let Some(ns) = &env.namespace {
                if namespace_eq_static(ns, namespace) {
                    sources.push(env.vars.iter());
                }
            }
        }
        EnvIterator {
            visited: BTreeSet::new(),
            sources,
        }
    }

}

/// Iterator over the bindings of an [`Env`], returned by [`Env::iter`].
pub struct EnvIterator<'a> {
    visited: BTreeSet<&'a str>,
    sources: Vec<indexmap::map::Iter<'a, Arc<str>, Value>>,
}

impl<'a> Iterator for EnvIterator<'a> {
    type Item = (&'a Arc<str>, &'a Value);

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

/// A binding pattern, used by `let`, function parameters and comprehensions.
///
/// The joker `_` matches a value and binds nothing. A list pattern may contain one rest
/// capture, `*name` or `*_`, at each nesting level. Serialization is untagged, so a plain
/// name serializes as a string.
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

/// Serialized form of [`BindingPattern`]: a string for a name, a list for a list pattern
/// and `{"rest": name}` for a rest capture. Jokers are stored as the names `_` and `*_`.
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
    /// Adds every name this pattern binds to `names` (jokers bind none). A closure leaves
    /// these names uncaptured, since its parameters shadow them.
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

    /// Checks that `value` matches the list pattern `self`, whose elements are `patterns`,
    /// and returns how many elements its rest capture takes (0 without one).
    ///
    /// # Errors
    ///
    /// A type error when `value` is not a list. [`Error::InvalidArgument`] when the pattern has
    /// more than one rest capture, or the list has the wrong length.
    pub(crate) fn list_extra(&self, patterns: &[BindingPattern], value: &Value) -> Result<usize> {
        let Value::List { list: values, .. } = value else {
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

    /// Matches `value` against this pattern and inserts the resulting bindings into `env`.
    ///
    /// A list pattern takes a list with exactly as many elements as it has sub-patterns, or
    /// at least as many when it contains a rest capture, which then receives the elements in
    /// between (possibly none).
    ///
    /// # Errors
    ///
    /// Fails when a list pattern meets a non-list or a list of the wrong length, when a list
    /// pattern has more than one rest capture, or when a rest capture stands outside a list.
    /// Bindings made before the failure stay in `env`.
    pub(crate) fn bind(&self, value: Value, env: &mut Env) -> Result<()> {
        match self {
            Self::Name(name) if name != "_" => {
                // can discard the result as we know the name is a valid identifier.
                let _ = env.insert(name.as_str(), value);
            }
            Self::List(patterns) => {
                let extra = self.list_extra(patterns, &value)?;
                let Value::List { list: values, .. } = &value else {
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
                            let _ = env.insert(name.as_str(), Value::list(values[index..end].into()));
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
