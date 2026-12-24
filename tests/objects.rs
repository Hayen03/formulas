//! Custom object types: construction, members and methods, operators, equality and keys,
//! ordering, serialization with automatic restoring, and registration.

use std::cmp::Ordering;
use std::fmt;
use std::hash::Hasher;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, LazyLock};

use formulas::{
    BinaryOperator, Constructor, Engine, Env, Error, Index, LookupError, Message, Namespace, Obj, ObjError, Properties,
    RegistryError, Resolver, Result, Type, TypeObj, UnaryOperator, Value,
};
use indexmap::IndexMap;

/// Counts the calls to `Point`'s resolver, to check that restoring happens once per value.
static RESOLVED: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, PartialEq)]
struct Point {
    x: i64,
    y: i64,
}

fn point(x: i64, y: i64) -> Value {
    Value::Obj(Obj::wrap(Point { x, y }))
}

fn int(value: &Value, what: &str) -> Result<i64> {
    match value {
        Value::Int(value) => Ok(*value),
        other => Err(Error::Type(Message::Owned(format!("{what} must be an int, not {}", other.diagnostic())))),
    }
}

fn receiver(args: &[Value]) -> Result<&Point> {
    match args.first() {
        Some(Value::Obj(obj)) => obj.cast::<Point>(),
        _ => Err(Error::Type(Message::Static("expected a Point receiver"))),
    }
}

impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Point({}, {})", self.x, self.y)
    }
}

static POINT_METHODS: LazyLock<Arc<IndexMap<Arc<str>, Value>>> = LazyLock::new(|| {
    Arc::new(IndexMap::from([Value::func("norm2", |args, _, _| {
        let p = receiver(args)?;
        Ok(Value::Int(p.x * p.x + p.y * p.y))
    })]))
});

static POINT_STATIC_METHODS: LazyLock<Arc<IndexMap<Arc<str>, Value>>> =
    LazyLock::new(|| Arc::new(IndexMap::from([Value::func("origin", |_, _, _| Ok(point(0, 0)))])));

static POINT: LazyLock<Namespace> = LazyLock::new(Point::build_type_path);
impl TypeObj for Point {
    const NAME: &'static str = "Point";

    fn type_path(&self) -> &'static Namespace {
        &POINT
    }

    fn constructor() -> Constructor {
        Arc::new(|args, _, _| match args {
            [x, y] => Ok(point(int(x, "x")?, int(y, "y")?)),
            _ => Err(Error::InvalidArgument(Message::Static("Point takes two arguments"))),
        })
    }

    fn resolver() -> Resolver {
        Arc::new(|properties, _| {
            RESOLVED.fetch_add(1, AtomicOrdering::SeqCst);
            let get = |name: &str| properties.get(name).ok_or_else(|| Error::InvalidArgument(Message::Static("missing property")));
            Ok(point(int(get("x")?, "x")?, int(get("y")?, "y")?))
        })
    }

    fn total_cmp(&self, rhs: &Self) -> Ordering {
        (self.x, self.y).cmp(&(rhs.x, rhs.y))
    }

    fn ser(&self) -> Result<Properties> {
        Ok(IndexMap::from([("x".into(), Value::Int(self.x)), ("y".into(), Value::Int(self.y))]))
    }

    fn try_binary(&self, op: BinaryOperator, rhs: &Value) -> Result<Value> {
        match (op, rhs) {
            (BinaryOperator::Add, Value::Obj(other)) if other.cast::<Point>().is_ok() => {
                let other = other.cast::<Point>()?;
                Ok(point(self.x + other.x, self.y + other.y))
            }
            (BinaryOperator::Multiply, Value::Int(k)) => Ok(point(self.x * k, self.y * k)),
            (BinaryOperator::Less, Value::Obj(other)) if other.cast::<Point>().is_ok() => {
                Ok(Value::Bool(self.total_cmp(other.cast::<Point>()?) == Ordering::Less))
            }
            _ => Err(Error::Obj(ObjError::UnsupportedOperation {
                operator: op.symbol(),
                left: Message::Static(Self::NAME),
                right: None,
            })),
        }
    }

    fn try_binary_r(&self, op: BinaryOperator, lhs: &Value) -> Result<Value> {
        match (op, lhs) {
            (BinaryOperator::Multiply, Value::Int(k)) => Ok(point(self.x * k, self.y * k)),
            // `[x, y] in p`: the point holds that coordinate pair.
            (BinaryOperator::In, Value::Int(coordinate)) => Ok(Value::Bool(*coordinate == self.x || *coordinate == self.y)),
            _ => Err(Error::Obj(ObjError::UnsupportedOperation {
                operator: op.symbol(),
                left: Message::Static("other"),
                right: Some(Message::Static(Self::NAME)),
            })),
        }
    }

    fn try_unary(&self, op: UnaryOperator) -> Result<Value> {
        match op {
            UnaryOperator::Negative => Ok(point(-self.x, -self.y)),
            _ => Err(Error::Obj(ObjError::UnsupportedOperation { operator: op.symbol(), left: Message::Static(Self::NAME), right: None })),
        }
    }

    fn truthy(&self) -> Result<bool> {
        Ok(self.x != 0 || self.y != 0)
    }

    fn index(&self, key: &Value) -> Result<Value> {
        match key {
            Value::Int(0) => Ok(Value::Int(self.x)),
            Value::Int(1) => Ok(Value::Int(self.y)),
            _ => Err(Error::InvalidArgument(Message::Static("a Point has indices 0 and 1"))),
        }
    }

    fn get_member(&self, member: Index) -> Result<Value> {
        match &member {
            Index::String(name) if name.as_ref() == "x" => Ok(Value::Int(self.x)),
            Index::String(name) if name.as_ref() == "y" => Ok(Value::Int(self.y)),
            _ => Err(Error::Lookup(LookupError::UnknownMember { member, value: Message::Static(Self::NAME) })),
        }
    }

    fn method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
        POINT_METHODS.clone()
    }

    fn static_method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
        POINT_STATIC_METHODS.clone()
    }

    fn display(&self) -> String {
        self.to_string()
    }

    fn display_raw(&self) -> String {
        self.to_string()
    }

    fn repr(&self) -> Arc<str> {
        self.to_string().into()
    }

    fn convert(&self, tp: &Type, _eng: &Engine) -> Result<Value> {
        match tp {
            Type::Str => Ok(Value::String(self.to_string().into())),
            Type::List => Ok(Value::list(vec![Value::Int(self.x), Value::Int(self.y)].into())),
            _ => Err(Error::Type(Message::Static("a Point converts to str and list only"))),
        }
    }

    fn hash_properties(&self, state: &mut dyn Hasher) {
        state.write_i64(self.x);
        state.write_i64(self.y);
    }
}

/// A scale factor: `point * Scale(k)` through the right-hand operator, and callable,
/// `Scale(k)(n) == n * k`.
#[derive(Debug, Clone)]
struct Scale(i64);

impl fmt::Display for Scale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Scale({})", self.0)
    }
}

static SCALE: LazyLock<Namespace> = LazyLock::new(Scale::build_type_path);
impl TypeObj for Scale {
    const NAME: &'static str = "Scale";

    fn type_path(&self) -> &'static Namespace {
        &SCALE
    }

    fn constructor() -> Constructor {
        Arc::new(|args, _, _| match args {
            [k] => Ok(Value::Obj(Obj::wrap(Scale(int(k, "k")?)))),
            _ => Err(Error::InvalidArgument(Message::Static("Scale takes one argument"))),
        })
    }

    fn resolver() -> Resolver {
        Arc::new(|properties, _| {
            let k = properties.get("k").ok_or_else(|| Error::InvalidArgument(Message::Static("missing k")))?;
            Ok(Value::Obj(Obj::wrap(Scale(int(k, "k")?))))
        })
    }

    fn total_cmp(&self, rhs: &Self) -> Ordering {
        self.0.cmp(&rhs.0)
    }

    fn ser(&self) -> Result<Properties> {
        Ok(IndexMap::from([("k".into(), Value::Int(self.0))]))
    }

    fn try_binary_r(&self, op: BinaryOperator, lhs: &Value) -> Result<Value> {
        match (op, lhs) {
            (BinaryOperator::Multiply, Value::Obj(obj)) => {
                let p = obj.cast::<Point>()?;
                Ok(point(p.x * self.0, p.y * self.0))
            }
            _ => Err(Error::Obj(ObjError::UnsupportedOperation { operator: op.symbol(), left: Message::Static("other"), right: Some(Message::Static(Self::NAME)) })),
        }
    }

    fn is_callable(&self) -> bool {
        true
    }

    fn call(&self, args: &[Value], _eng: &mut Engine, _env: &Env) -> Result<Value> {
        match args {
            [n] => Ok(Value::Int(int(n, "n")? * self.0)),
            _ => Err(Error::InvalidArgument(Message::Static("a Scale takes one argument"))),
        }
    }

    fn method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
        Arc::default()
    }

    fn static_method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
        Arc::default()
    }

    fn display(&self) -> String {
        self.to_string()
    }

    fn display_raw(&self) -> String {
        self.to_string()
    }

    fn repr(&self) -> Arc<str> {
        self.to_string().into()
    }

    fn convert(&self, _tp: &Type, _eng: &Engine) -> Result<Value> {
        Err(Error::Type(Message::Static("a Scale converts to nothing")))
    }

    fn hash_properties(&self, state: &mut dyn Hasher) {
        state.write_i64(self.0);
    }
}

fn engine() -> Engine {
    Engine::new(Some(1))
        .register::<Point>()
        .unwrap_or_else(|_| panic!("Point registers"))
        .register::<Scale>()
        .unwrap_or_else(|_| panic!("Scale registers"))
}

fn eval(source: &str) -> Value {
    engine().evaluate(source, &Env::new()).unwrap_or_else(|error| panic!("`{source}` failed: {error:#}"))
}

fn eval_err(source: &str) -> Error {
    match engine().evaluate(source, &Env::new()) {
        Ok(value) => panic!("`{source}` succeeded with {value}"),
        Err(error) => error,
    }
}

#[test]
fn construction_members_and_methods() {
    assert_eq!(eval("Point(1, 2).x"), Value::Int(1));
    assert_eq!(eval("Point(1, 2).y"), Value::Int(2));
    assert_eq!(eval("Point(1, 2)[1]"), Value::Int(2));
    assert_eq!(eval("Point(3, 4).norm2()"), Value::Int(25));
    assert_eq!(eval("Point.origin().x"), Value::Int(0));
    assert_eq!(eval("type(Point(1, 2)) == Point"), Value::Bool(true));
    assert_eq!(eval("str(Point(1, 2))"), Value::String("Point(1, 2)".into()));
    assert_eq!(eval("list(Point(1, 2))"), Value::list(vec![Value::Int(1), Value::Int(2)].into()));
    assert_eq!(eval("bool(Point(0, 0))"), Value::Bool(false));
    assert_eq!(eval("'yes' if Point(0, 1) else 'no'"), Value::String("yes".into()));
    assert_eq!(eval("Scale(3)(5)"), Value::Int(15));
}

#[test]
fn construction_and_member_errors() {
    let error = eval_err("Point(1)");
    assert!(matches!(error.without_context(), Error::InvalidArgument(_)), "{error:#}");
    let error = eval_err("Point(1, 2).z");
    assert!(matches!(error.without_context(), Error::Lookup(LookupError::UnknownMember { .. })), "{error:#}");
    let error = eval_err("Point.missing()");
    assert!(matches!(error.without_context(), Error::Lookup(LookupError::UnknownMember { .. })), "{error:#}");
    let error = eval_err("int(Point(1, 2))");
    assert!(matches!(error.without_context(), Error::Type(_)), "{error:#}");
}

#[test]
fn operators_dispatch_to_both_operands() {
    assert_eq!(eval("Point(1, 2) + Point(3, 4) == Point(4, 6)"), Value::Bool(true));
    assert_eq!(eval("(Point(1, 2) * 3).y"), Value::Int(6));
    // The left operand does not support it: the right-hand operator applies.
    assert_eq!(eval("(3 * Point(1, 2)).y"), Value::Int(6));
    // Point does not define `* Scale`, so Scale's right-hand operator applies.
    assert_eq!(eval("(Point(1, 2) * Scale(10)).x"), Value::Int(10));
    assert_eq!(eval("(-Point(1, 2)).x"), Value::Int(-1));
    assert_eq!(eval("not Point(0, 0)"), Value::Bool(true));
    assert_eq!(eval("Point(1, 2) < Point(1, 3)"), Value::Bool(true));
    assert_eq!(eval("2 in Point(1, 2)"), Value::Bool(true));
    assert_eq!(eval("5 not in Point(1, 2)"), Value::Bool(true));
    assert_eq!(eval("Point(1, 2) xor Point(0, 0)"), Value::Bool(true));

    let error = eval_err("Point(1, 2) - Point(1, 2)");
    assert!(error.is_unsupported_operation(), "{error:#}");
    let error = eval_err("Scale(2) + Scale(3)");
    assert!(error.is_unsupported_operation(), "{error:#}");
}

#[test]
fn equality_falls_back_to_the_total_order() {
    assert_eq!(eval("Point(1, 2) == Point(1, 2)"), Value::Bool(true));
    assert_eq!(eval("Point(1, 2) != Point(2, 1)"), Value::Bool(true));
    assert_eq!(eval("Point(1, 2) === Point(1, 2)"), Value::Bool(true));
    assert_eq!(eval("Point(1, 2) == Scale(1)"), Value::Bool(false));
    assert_eq!(eval("Point(1, 2) == 1"), Value::Bool(false));
    assert_eq!(eval("Point(1, 2) in [Point(0, 0), Point(1, 2)]"), Value::Bool(true));
}

#[test]
fn objects_are_dictionary_keys() {
    assert_eq!(eval("{Point(1, 2): 'a', Point(3, 4): 'b'}[Point(3, 4)]"), Value::String("b".into()));
    assert_eq!(eval("len({Point(1, 2): 1, Point(1, 2): 2})"), Value::Int(1));
}

#[test]
fn objects_order_last_by_type_then_by_their_order() {
    assert_eq!(
        eval("[Point(2, 0), 'text', Scale(1), Point(1, 5), 3].sort()"),
        eval("[3, 'text', Point(1, 5), Point(2, 0), Scale(1)]"),
    );
}

#[test]
fn serialized_objects_restore_as_they_enter_evaluation() {
    let mut engine = engine();
    let value = engine.evaluate("[Point(1, 2), {'k': Point(3, 4)}, Scale(2)]", &Env::new()).unwrap();
    let json = serde_json::to_string(&value).unwrap();
    let loaded: Value = serde_json::from_str(&json).unwrap();
    assert!(!loaded.is_resolved());
    let Value::List { list: items, .. } = &loaded else { panic!("expected a list") };
    let Value::Obj(first) = &items[0] else { panic!("expected an object") };
    assert!(!first.is_resolved());
    assert!(first.cast::<Point>().is_err());

    let mut env = Env::new();
    env.insert("saved", loaded.clone()).unwrap();
    assert_eq!(engine.evaluate("saved[0] + saved[1].k", &env).unwrap(), point(4, 6));
    assert_eq!(engine.evaluate("saved[2](7)", &env).unwrap(), Value::Int(14));
    assert_eq!(engine.evaluate("str(saved[0])", &env).unwrap(), Value::String("Point(1, 2)".into()));
    assert_eq!(engine.format("at $saved".into(), &env).unwrap().as_ref(), r#"at [Point(1, 2), {"k": Point(3, 4)}, Scale(2)]"#);

    // Restoring on request gives the same value as before serializing.
    let restored = engine.restore_value(&loaded).unwrap();
    assert!(restored.is_resolved());
    assert_eq!(restored, value);
}

#[test]
fn a_value_read_several_times_restores_once_per_evaluation() {
    let mut engine = engine();
    let json = serde_json::to_string(&point(1, 2)).unwrap();
    let mut env = Env::new();
    env.insert("p", serde_json::from_str(&json).unwrap()).unwrap();
    let before = RESOLVED.load(AtomicOrdering::SeqCst);
    assert_eq!(engine.evaluate("sum([p.x for _ in range(10)]) + p.y", &env).unwrap(), Value::Int(12));
    // Tests run in parallel: other tests may resolve points meanwhile, but this evaluation
    // alone would have resolved `p` eleven times without the cache.
    let resolved = RESOLVED.load(AtomicOrdering::SeqCst) - before;
    assert!(resolved < 11, "restored {resolved} times");
}

#[test]
fn unresolved_dictionary_keys_restore_before_lookup() {
    let mut engine = engine();
    let dict = engine.evaluate("{Point(1, 2): 'found'}", &Env::new()).unwrap();
    let loaded: Value = serde_json::from_str(&serde_json::to_string(&dict).unwrap()).unwrap();
    let mut env = Env::new();
    env.insert("d", loaded).unwrap();
    assert_eq!(engine.evaluate("d[Point(1, 2)]", &env).unwrap(), Value::String("found".into()));
}

#[test]
fn methods_restore_by_owner_type() {
    let mut engine = engine();
    let method = engine.evaluate("Point(3, 4).norm2", &Env::new()).unwrap();
    let json = serde_json::to_string(&method).unwrap();
    assert!(json.contains("Point"), "{json}");
    let mut env = Env::new();
    env.insert("f", serde_json::from_str(&json).unwrap()).unwrap();
    assert_eq!(engine.evaluate("f(Point(3, 4))", &env).unwrap(), Value::Int(25));
}

#[test]
fn restoring_fails_for_unregistered_types() {
    let json = serde_json::to_string(&point(1, 2)).unwrap();
    let mut env = Env::new();
    env.insert("p", serde_json::from_str(&json).unwrap()).unwrap();
    let error = Engine::new(None).evaluate("p.x", &env).unwrap_err();
    assert!(
        matches!(error.without_context(), Error::Registry(RegistryError::UnregisteredType(path)) if path.len() == 1 && path[0].as_ref() == "Point"),
        "{error:#}"
    );
}

#[test]
fn registration_refuses_reserved_and_duplicate_names() {
    #[derive(Debug)]
    struct Named<const N: usize>;
    impl<const N: usize> fmt::Display for Named<N> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(Self::NAME)
        }
    }
    static NAMED: LazyLock<[Namespace; 5]> = LazyLock::new(|| [
        Named::<0>::build_type_path(),
        Named::<1>::build_type_path(),
        Named::<2>::build_type_path(),
        Named::<3>::build_type_path(),
        Named::<4>::build_type_path(),
    ]);
    impl<const N: usize> TypeObj for Named<N> {
        const NAME: &'static str = ["int", "if", "args", "1st", "Point"][N];
        fn type_path(&self) -> &'static Namespace {
            &NAMED[N]
        }
        fn constructor() -> Constructor {
            Arc::new(|_, _, _| Ok(Value::Null))
        }
        fn resolver() -> Resolver {
            Arc::new(|_, _| Ok(Value::Null))
        }
        fn total_cmp(&self, _rhs: &Self) -> Ordering {
            Ordering::Equal
        }
        fn ser(&self) -> Result<Properties> {
            Ok(Properties::new())
        }
        fn method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
            Arc::default()
        }
        fn static_method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
            Arc::default()
        }
        fn display(&self) -> String {
            self.to_string()
        }
        fn display_raw(&self) -> String {
            self.to_string()
        }
        fn repr(&self) -> Arc<str> {
            Self::NAME.into()
        }
        fn convert(&self, _tp: &Type, _eng: &Engine) -> Result<Value> {
            Ok(Value::Null)
        }
        fn hash_properties(&self, _state: &mut dyn Hasher) {}
    }

    let mut engine = engine();
    assert!(matches!(engine.add_type::<Named<0>>(), Err(RegistryError::ReservedName(_))));
    assert!(matches!(engine.add_type::<Named<1>>(), Err(RegistryError::ReservedName(_))));
    assert!(matches!(engine.add_type::<Named<2>>(), Err(RegistryError::ReservedName(_))));
    assert!(matches!(engine.add_type::<Named<3>>(), Err(RegistryError::ReservedName(_))));
    assert!(matches!(engine.add_type::<Named<4>>(), Err(RegistryError::DuplicateType(_))));
    assert!(engine.has_type("Point"));
    assert!(engine.register::<Point>().is_err());
}

#[test]
fn bindings_shadow_registered_types() {
    assert_eq!(eval("let Point = 3 for Point + 1"), Value::Int(4));
}

#[test]
fn casting_reports_the_found_type() {
    let Value::Obj(obj) = point(1, 2) else { unreachable!() };
    assert_eq!(obj.cast::<Point>().unwrap(), &Point { x: 1, y: 2 });
    match obj.cast::<Scale>() {
        Err(Error::Obj(ObjError::MismatchedCast { expected: "Scale", found })) => assert_eq!(found.to_string(), "Point"),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn objects_work_without_allocating() {
    let mut engine = engine().with_allow_alloc(false);
    let mut env = Env::new();
    env.insert("p", point(3, 4)).unwrap();
    env.insert("q", point(3, 4)).unwrap();
    let ast = formulas::compile_expr("p.x + p[1] + (p == q) + (type(p) == Point)").unwrap();
    assert_eq!(engine.evalexpr(&ast, &env).unwrap(), Value::Int(9));
}

/// A type in the namespace `geo`, named like the root `Point`: the two stay distinct.
#[derive(Debug, PartialEq)]
struct GeoPoint {
    id: i64,
}

impl fmt::Display for GeoPoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "geo::Point({})", self.id)
    }
}

static GEO_POINT: LazyLock<Namespace> = LazyLock::new(GeoPoint::build_type_path);
static GEO_POINT_METHODS: LazyLock<Arc<IndexMap<Arc<str>, Value>>> = LazyLock::new(|| {
    Arc::new(IndexMap::from([Value::func("id", |arguments, _, _| match &arguments[0] {
        Value::Obj(obj) => Ok(Value::Int(obj.cast::<GeoPoint>()?.id)),
        other => Err(Error::Type(Message::Owned(format!("expected a geo::Point, got {other}")))),
    })]))
});
static GEO_POINT_STATIC_METHODS: LazyLock<Arc<IndexMap<Arc<str>, Value>>> =
    LazyLock::new(|| Arc::new(IndexMap::from([Value::func("unit", |_, _, _| Ok(Value::Obj(Obj::wrap(GeoPoint { id: 1 }))))])));

impl TypeObj for GeoPoint {
    const NAME: &'static str = "Point";
    const NAMESPACE: &'static [&'static str] = &["geo"];
    fn type_path(&self) -> &'static Namespace {
        &GEO_POINT
    }
    fn constructor() -> Constructor {
        Arc::new(|arguments, _, _| Ok(Value::Obj(Obj::wrap(GeoPoint { id: int(&arguments[0], "id")? }))))
    }
    fn resolver() -> Resolver {
        Arc::new(|properties, _| Ok(Value::Obj(Obj::wrap(GeoPoint { id: int(&properties["id"], "id")? }))))
    }
    fn total_cmp(&self, rhs: &Self) -> Ordering {
        self.id.cmp(&rhs.id)
    }
    fn ser(&self) -> Result<Properties> {
        Ok(Properties::from([("id".into(), Value::Int(self.id))]))
    }
    fn method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
        GEO_POINT_METHODS.clone()
    }
    fn static_method_registry() -> Arc<IndexMap<Arc<str>, Value>> {
        GEO_POINT_STATIC_METHODS.clone()
    }
    fn display(&self) -> String {
        self.to_string()
    }
    fn display_raw(&self) -> String {
        self.to_string()
    }
    fn repr(&self) -> Arc<str> {
        self.to_string().into()
    }
    fn convert(&self, tp: &Type, _eng: &Engine) -> Result<Value> {
        Err(Error::Type(Message::Owned(format!("Cannot convert a geo::Point to {tp}"))))
    }
    fn hash_properties(&self, state: &mut dyn Hasher) {
        state.write_i64(self.id);
    }
}

#[test]
fn namespaced_types_live_beside_root_types() {
    let mut engine = engine().register::<GeoPoint>().unwrap_or_else(|_| panic!("geo::Point registers"));
    let env = Env::new();
    let mut eval = |source: &str| engine.evaluate(source, &env).unwrap();
    assert_eq!(eval("geo::Point(7).id()"), Value::Int(7));
    assert_eq!(eval("geo::Point.unit().id()"), Value::Int(1));
    assert_eq!(eval("Point(1, 2).x"), Value::Int(1));
    assert_eq!(eval("type(geo::Point(7)) == geo::Point"), Value::Bool(true));
    assert_eq!(eval("type(geo::Point(7)) == Point"), Value::Bool(false));
    assert_eq!(eval("str(type(geo::Point(7)))"), Value::String("geo::Point".into()));
    assert_eq!(eval("geo::Point(7) == geo::Point(7)"), Value::Bool(true));
    // Root types sort before the types of a namespace with the same name.
    assert_eq!(eval("[geo::Point(1), Point(0, 0)].sort()[0].x"), Value::Int(0));

    let Value::Obj(obj) = eval("geo::Point(7)") else { unreachable!() };
    assert_eq!(obj.type_name().as_ref(), "Point");
    assert_eq!(obj.namespace().iter().map(|segment| segment.as_ref()).collect::<Vec<_>>(), ["geo"]);

    let json = serde_json::to_string(&Value::Obj(obj)).unwrap();
    assert!(json.contains(r#""namespace":["geo"]"#), "{json}");
    let mut env = Env::new();
    env.insert("p", serde_json::from_str(&json).unwrap()).unwrap();
    assert_eq!(engine.evaluate("p.id()", &env).unwrap(), Value::Int(7));
    let error = self::engine().evaluate("p.id()", &env).unwrap_err();
    assert!(
        matches!(error.without_context(), Error::Registry(RegistryError::UnregisteredType(path)) if path.len() == 2),
        "{error:#}"
    );
    assert!(engine.has_type("geo::Point"));
    assert!(!engine.has_type("geo::Missing"));
    assert!(matches!(engine.add_type::<GeoPoint>(), Err(RegistryError::DuplicateType(_))));
}
