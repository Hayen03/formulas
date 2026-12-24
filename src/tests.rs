use std::sync::Arc;

use indexmap::IndexMap;

use crate::{builtins::GLOBAL_ENV, func::FunctionSerializer};

use super::*;
use crate::expr::ExprSerializer;

#[test]
fn type_names_are_literals_and_type_returns_types() {
    let mut engine = engine();
    let mut env = Env::new();
    for name in ["bool", "int", "float", "str", "char", "list", "dict", "func", "type"] {
        let expected = Value::Type(Type::from_name(name).unwrap());
        let _ = env.insert(name, Value::Int(99));
        let ast = Parser::new(Tokenizer::new(name).tokenize().unwrap()).parse().unwrap();
        assert_eq!(ast, Expr::Literal(expected.clone()));
        assert_eq!(engine.evaluate(name, &env).unwrap(), expected);
        assert_eq!(engine.evaluate(&format!("${name}"), &env).unwrap(), expected);
        assert_eq!(engine.evalexpr(&Expr::Variable(name.into()), &env).unwrap(), expected);
        assert_eq!(Expr::try_from(ExprSerializer::Variable(name.into())).unwrap(), ast);
    }
    for (source, expected) in [
        ("type(null)", Type::Null), ("type(false)", Type::Bool),
        ("type(1)", Type::Int), ("type(1.0)", Type::Float),
        ("type('a')", Type::Str), ("type(c'a')", Type::Char), ("type([])", Type::List),
        ("type({})", Type::Dict), ("type(fn -> 1)", Type::Func),
        ("type(sum)", Type::Func), ("type(int)", Type::Type),
        ("type(type)", Type::Type), ("type(type(null))", Type::Type),
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), Value::Type(expected), "{source}");
    }
    assert_eq!(engine.evaluate("null", &env).unwrap(), Value::Null);
    assert_eq!(engine.evaluate("None", &env).unwrap(), Value::Null);
    assert_eq!(engine.evaluate("type(1) == 'int'", &env).unwrap(), Value::Bool(false));
    assert_eq!(engine.format("$int ${int} $type".into(), &env).unwrap().as_ref(), "int int type");
    let mut bare_engine = Engine::new(Some(1)).with_globals(Env::new());
    assert_eq!(bare_engine.evaluate("type(int('12')) == int", &Env::new()).unwrap(), Value::Bool(true));
}

#[test]
fn reserved_types_cannot_be_bound_but_can_be_property_names() {
    use crate::err::SyntaxError;

    for name in ["bool", "int", "float", "str", "char", "list", "dict", "func", "type"] {
        for source in [
            format!("let {name} = 1 for 0"), format!("fn {name} -> 0"),
            format!("let [*{name}] = [] for 0"), format!("[0 for {name} in []]"),
            format!("let ${name} = 1 for 0"),
        ] {
            let error = validate_formula_syntax(&source).unwrap_err();
            assert!(matches!(error.without_context(), Error::Syntax {
                kind: SyntaxError::InvalidBinding { .. }, ..
            }), "{source}: {error:#}");
        }
        assert_eq!(engine().evaluate(&format!("{{'{name}': 7}}.{name}"), &Env::new()).unwrap(), Value::Int(7));
    }
}

#[test]
fn callable_types_convert_values_and_report_errors() {
    let mut engine = engine();
    for (source, expected) in [
        ("int('42')", "42"), ("float('2.5')", "2.5"), ("bool([])", "false"),
        ("str(int)", "'int'"), ("str('x')", "'\"x\"'"),
        ("list('aé')", "['a', 'é']"), ("list({'a': 1, 'b': 2})", "['a', 'b']"),
        ("list([1, 2])", "[1, 2]"), ("dict([])", "{}"),
        ("dict([['a', 1], ['a', 2], ['b', 3]])", "{'a': 2, 'b': 3}"),
        ("dict({'a': 1})", "{'a': 1}"), ("func(fn x -> x + 1)(2)", "3"),
        ("type(null)(null)", "null"), ("let convert = int for convert('7')", "7"),
        ("apply(int, ['7'])", "7"), ("{'convert': int}.convert('7')", "7"),
        ("{'convert': int}['convert']('7')", "7"),
        ("['1', '2'].map(fn x -> int(x))", "[1, 2]"),
        ("try(fn -> error('bad'), type)", "dict"),
    ] {
        let expected = engine.evaluate(expected, &Env::new()).unwrap();
        assert_eq!(engine.evaluate(source, &Env::new()).unwrap(), expected, "{source}");
    }
    for source in ["int([])", "list(1)", "dict([1])", "dict([['a']])", "func(int)", "type(null)(1)"] {
        let error = engine.evaluate(source, &Env::new()).unwrap_err();
        assert!(matches!(error.without_context(), Error::Type(_)), "{source}: {error:#}");
    }
    for source in ["int()", "int(1, 2)", "type()", "list()", "type(null)()"] {
        let error = engine.evaluate(source, &Env::new()).unwrap_err();
        assert!(matches!(error.without_context(), Error::Arity { .. }), "{source}: {error:#}");
    }
}

#[test]
fn types_preserve_identity_ordering_and_serialization() {
    let mut engine = engine();
    for kind in [Type::Null, Type::Bool, Type::Int, Type::Float,
        Type::Str, Type::Char, Type::List, Type::Dict, Type::Func, Type::Type] {
        let value = Value::Type(kind);
        assert!(value.truthy().unwrap());
        assert!(value.is_callable());
        assert_eq!(value.type_name().as_ref(), "type");
        assert!(value.strict_eq(&value.clone()));
        let json = serde_json::to_string(&value).unwrap();
        let restored: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, value);
        assert_eq!(engine.evaluate(&value.to_string(), &Env::new()).unwrap(), value);
        let ast = Expr::Literal(value);
        let saved = serde_json::to_string(&ExprSerializer::try_from(&ast).unwrap()).unwrap();
        assert_eq!(Expr::try_from(serde_json::from_str::<ExprSerializer>(&saved).unwrap()).unwrap(), ast);
    }
    assert!(serde_json::from_str::<Value>(r#"{"Type":"imaginary"}"#).is_err());
    assert_eq!(engine.evaluate("int === type(1) and int != float", &Env::new()).unwrap(), Value::Bool(true));
    assert_eq!(engine.evaluate("[int, float, int].unique()", &Env::new()).unwrap(),
        Value::list(vec![Value::Type(Type::Int), Value::Type(Type::Float)].into()));
    assert_eq!(engine.evaluate("order(int, float)", &Env::new()).unwrap(), Value::Int(-1));
    assert_eq!(engine.evaluate("order(sum, int)", &Env::new()).unwrap(), Value::Int(-1));
}

#[test]
fn type_values_survive_closures_and_legacy_builtin_loading() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("int", Value::Int(99));
    let closure = engine.evaluate("fn x -> int(x)", &env).unwrap();
    let Value::Func(function) = &closure else { panic!("expected function") };
    let Function::User(function) = function.as_ref() else { panic!("expected user function") };
    assert!(!function.captures.contains_key("int"));
    let closure = engine.evaluate("let convert = int for fn x -> convert(x)", &env).unwrap();
    let restored: Value = serde_json::from_str(&serde_json::to_string(&closure).unwrap()).unwrap();
    assert_eq!(restored.call(&[Value::String("42".into())], &mut engine, &Env::new()).unwrap(), Value::Int(42));
    
    engine = engine.with_max_rec(0);
    let error = engine.evaluate("int(1)", &Env::new()).unwrap_err();
    assert!(matches!(error.without_context(), Error::Limit(LimitError::Recursion { .. })));
}

#[test]
fn jokers_are_expressions_but_cannot_be_evaluated() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("_", Value::Int(42));
    for source in [
        "_", "1 + _", "_ + 1", "-_", "not _", "[_]", "{'a': _}",
        "[1][_]", "[1][_:]", "_(1)", "(fn x -> x)(_)",
        "let _ = _ for 1", "let _ = 42 for _", "(fn _ -> _)(42)",
    ] {
        let ast = Parser::new(Tokenizer::new(source).tokenize().unwrap()).parse().unwrap();
        let rendered = ast.to_string();
        assert_eq!(Parser::new(Tokenizer::new(&rendered).tokenize().unwrap()).parse().unwrap(), ast);
        let json = serde_json::to_string(&ExprSerializer::try_from(&ast).unwrap()).unwrap();
        let restored = Expr::try_from(serde_json::from_str::<ExprSerializer>(&json).unwrap()).unwrap();
        assert_eq!(restored, ast);
        let error = engine.evaluate(source, &env).unwrap_err();
        assert_eq!(error.without_context(), &Error::InvalidJoker, "{source}");
    }
    for (source, expected) in [
        ("_ if false else 1", Value::Int(1)),
        ("1 if true else _", Value::Int(1)),
        ("false and _", Value::Bool(false)),
        ("true or _", Value::Bool(true)),
        ("1 ?? _", Value::Int(1)),
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), expected, "{source}");
    }
    assert_eq!(parse_next("_, suffix").unwrap(), (Expr::Joker, 1));
    let closure = engine.evaluate("fn -> _", &env).unwrap();
    let Value::Func(function) = &closure else { panic!("expected a function") };
    let Function::User(function) = function.as_ref() else { panic!("expected a user function") };
    assert!(!function.captures.contains_key("_"));
    assert_eq!(closure.call(&[], &mut engine, &Env::new()).unwrap_err().without_context(),
        &Error::InvalidJoker);
}

#[test]
fn joker_patterns_preserve_serialization_and_discard_values() {
    for (pattern, saved) in [
        (BindingPattern::Joker, serde_json::json!("_")),
        (BindingPattern::RestJoker, serde_json::json!({"rest": "_"})),
        (BindingPattern::List(vec![BindingPattern::Joker, BindingPattern::RestJoker]),
            serde_json::json!(["_", {"rest": "_"}])),
    ] {
        assert_eq!(serde_json::to_value(&pattern).unwrap(), saved);
        assert_eq!(serde_json::from_value::<BindingPattern>(saved).unwrap(), pattern);
    }
    for (name, expected) in [("_", BindingPattern::Joker), ("*_", BindingPattern::RestJoker)] {
        assert_eq!(BindingPattern::from(name), expected);
        assert_eq!(BindingPattern::from(name.to_owned()), expected);
        assert_eq!(BindingPattern::from(Arc::<str>::from(name)), expected);
    }
    let mut engine = engine();
    for (source, expected) in [
        ("let [*_, last] = [1, 2, 3] for last", "3"),
        ("let [*_, last] = [1] for last", "1"),
        ("let [first, *_] = [1, 2, 3] for first", "1"),
        ("let [first, *_, last] = [1, 2] for [first, last]", "[1, 2]"),
        ("let [*_] = [] for exists('_')", "false"),
        ("let [*_] = [1, 2] for exists('_')", "false"),
        ("let _ = 1, _ = 2 for exists('_')", "false"),
        ("(fn _, _ -> exists('_'))(1, 2)", "false"),
        ("(fn [_, *_, last] -> last)([1, 2, 3, 4])", "4"),
        ("[last for *_, last in [[1], [1, 2, 3]]]", "[1, 3]"),
        ("[first for first, *_ in [[1], [2, 3, 4]]]", "[1, 2]"),
        ("[exists('_') for _ in [1, 2]]", "[false, false]"),
    ] {
        let ast = Parser::new(Tokenizer::new(source).tokenize().unwrap()).parse().unwrap();
        let json = serde_json::to_string(&ExprSerializer::try_from(&ast).unwrap()).unwrap();
        let restored = Expr::try_from(serde_json::from_str::<ExprSerializer>(&json).unwrap()).unwrap();
        assert_eq!(restored, ast);
        let expected = engine.evaluate(expected, &Env::new()).unwrap();
        assert_eq!(engine.evalexpr(&restored, &Env::new()).unwrap(), expected, "{source}");
        assert_eq!(engine.evaluate(&restored.to_string(), &Env::new()).unwrap(), expected, "{source}");
    }
}

#[test]
fn joker_rest_patterns_obey_shape_and_syntax_rules() {
    use crate::err::SyntaxError;

    for source in [
        "let [*_, *_] = [] for 1", "fn [*_, *rest] -> 1",
        "[1 for *_, *_ in []]", "[1 for *_, *rest in []]",
        "[1 for *rest, *_ in []]",
    ] {
        for error in [validate_formula_syntax(source).unwrap_err(), parse_next(source).unwrap_err()] {
            assert!(matches!(error.without_context(), Error::Syntax {
                kind: SyntaxError::MultipleRestPatterns, ..
            }), "{source}: {error:#}");
        }
    }
    for source in ["let *_ = [] for 1", "fn *_ -> 1", "[1 for *_ in []]"] {
        assert!(validate_formula_syntax(source).is_err(), "{source}");
        assert!(parse_next(source).is_err(), "{source}");
    }
    for source in ["let [first, *_, last] = [1] for last", "(fn [_, *_] -> 1)([])"] {
        let error = engine().evaluate(source, &Env::new()).unwrap_err();
        assert!(matches!(error.without_context(), Error::InvalidArgument(_)), "{source}: {error:#}");
    }
}

#[test]
fn underscore_is_reserved_but_longer_identifiers_and_string_keys_work() {
    assert_eq!(Tokenizer::new("_ _name name_ __").tokenize().unwrap(), vec![
        Token::Joker, Token::Identifier("_name".into()),
        Token::Identifier("name_".into()), Token::Identifier("__".into()), Token::End,
    ]);
    assert!(validate_formula_syntax("{'_': 1}._").is_err());
    assert_eq!(engine().evaluate("{'_': 1}['_']", &Env::new()).unwrap(), Value::Int(1));
    assert_eq!(engine().evaluate("let _name = 1, name_ = 2, __ = 3 for _name + name_ + __",
        &Env::new()).unwrap(), Value::Int(6));
}

#[test]
fn rest_patterns_bind_prefixes_suffixes_and_nested_lists() {
    let mut engine = engine();
    let env = Env::new();
    for (source, expected) in [
        ("let [head, *tail] = [1, 2, 3] for [head, tail]", "[1, [2, 3]]"),
        ("let [head, *tail] = [1] for [head, tail]", "[1, []]"),
        ("let [*prefix, last] = [1, 2, 3] for [prefix, last]", "[[1, 2], 3]"),
        ("let [first, *middle, last] = [1, 2, 3, 4] for [first, middle, last]", "[1, [2, 3], 4]"),
        ("let [first, *middle, last] = [1, 2] for [first, middle, last]", "[1, [], 2]"),
        ("let [*all,] = [] for all", "[]"),
        ("let [*all] = [1, 2] for all", "[1, 2]"),
        ("let [[x, *xs], *rows] = [[1, 2, 3], [4]] for [x, xs, rows]", "[1, [2, 3], [[4]]]"),
        ("let [[*xs], [*ys]] = [[1, 2], [3]] for [xs, ys]", "[[1, 2], [3]]"),
        ("let _ = 99 for let [_, *_, last] = [1, 2, 3] for last", "3"),
        ("let [head, *tail] = [1, 2, 3], total = tail.sum() for head + total", "6"),
        ("(fn [first, *middle, last], offset -> first + middle.sum() + last + offset)([1, 2, 3, 4], 10)", "20"),
        ("(fn [*all] -> all)([])", "[]"),
    ] {
        let expected = engine.evaluate(expected, &env).unwrap();
        assert_eq!(engine.evaluate(source, &env).unwrap(), expected, "{source}");
    }
    assert!(env.get("tail").is_none());
}

#[test]
fn comprehension_patterns_support_nested_lists_and_rest() {
    let mut engine = engine();
    let env = Env::new();
    for (source, expected) in [
        ("[a + b for [a, b] in [[1, 2], [3, 4]]]", "[3, 7]"),
        ("[[head, tail] for [head, *tail] in [[1, 2, 3], [4]]]", "[[1, [2, 3]], [4, []]]"),
        ("[tail for head, *tail in [[1, 2, 3], [4]]]", "[[2, 3], []]"),
        ("[prefix for *prefix, last in [[1, 2, 3], [4]]]", "[[1, 2], []]"),
        ("[middle for first, *middle, last in [[1, 2, 3], [4, 5]]]", "[[2], []]"),
        ("[all for [*all] in [[], [1, 2]]]", "[[], [1, 2]]"),
        ("[x + y + tail.sum() for [x, [y, *tail]] in [[1, [2, 3, 4]]]]", "[10]"),
        ("[last for [_, *_, last] in [[1, 2, 3]]]", "[3]"),
        ("[head for [head, *tail] in [[1], [2, 3]] if tail]", "[2]"),
        ("{key: tail for [key, head, *tail] in [['a', 1, 2], ['b', 3]]}", "{'a': [2], 'b': []}"),
        ("{key: tail for key, [head, *tail] in {'a': [1, 2, 3], 'b': [4]}}", "{'a': [2, 3], 'b': []}"),
        ("[a + b for [a, b], _ in [[[1, 2], 99]]]", "[3]"),
        ("[key for key in {'a': 1, 'b': 2}]", "['a', 'b']"),
        ("[value for key, value in {'a': 1, 'b': 2}]", "[1, 2]"),
        ("[ch for ch in 'ab']", "['a', 'b']"),
        ("[1 for [] in [[], []]]", "[1, 1]"),
        ("[tail for [head, *tail] in []]", "[]"),
    ] {
        let expected = engine.evaluate(expected, &env).unwrap();
        assert_eq!(engine.evaluate(source, &env).unwrap(), expected, "{source}");
    }
}

#[test]
fn pattern_failures_report_shape_and_syntax_errors() {
    use crate::err::SyntaxError;

    for source in [
        "let [a, *rest, b] = [1] for rest",
        "let [a, b] = [1, 2, 3] for a",
        "(fn [a, *rest] -> rest)([])",
        "[a for [a, *rest] in [[]]]",
        "[a for a, b in [[1]]]",
        "[a for [a, [b, *rest]] in [[1, []]]]",
        "[a for [a, b] in [[1]] if false]",
    ] {
        let error = engine().evaluate(source, &Env::new()).unwrap_err();
        assert!(matches!(error.without_context(), Error::InvalidArgument(_)), "{source}: {error:#}");
    }
    for source in [
        "let [*rest] = 'abc' for rest",
        "(fn [*rest] -> rest)(1)",
        "[a for [a, *rest] in [1]]",
        "[a for a, *rest in [1]]",
    ] {
        let error = engine().evaluate(source, &Env::new()).unwrap_err();
        assert!(matches!(error.without_context(), Error::Type(_)), "{source}: {error:#}");
    }
    for source in [
        "let [*a, *b] = [] for a",
        "fn [*a, *b] -> a",
        "[a for [*a, *b] in []]",
        "[a for *a, *b in []]",
    ] {
        let error = validate_formula_syntax(source).unwrap_err();
        assert!(matches!(error.without_context(), Error::Syntax {
            kind: SyntaxError::MultipleRestPatterns, ..
        }), "{source}: {error:#}");
    }
    for source in [
        "let [a, *a] = [1] for a",
        "fn [a, *rest], rest -> a",
        "[a for [a, *rest], rest in []]",
        "[a for a, a in []]",
    ] {
        let error = validate_formula_syntax(source).unwrap_err();
        assert!(matches!(error.without_context(), Error::Syntax {
            kind: SyntaxError::DuplicateBinding { .. }, ..
        }), "{source}: {error:#}");
    }
    for source in [
        "let *rest = [] for rest", "fn *rest -> rest", "[rest for *rest in []]",
        "let [*] = [] for 1", "let [*[a]] = [] for a", "fn [*args] -> 1",
        "[1 for [*for] in []]", "let [a, *", "[a for [a, *rest] in",
    ] {
        assert!(validate_formula_syntax(source).is_err(), "{source}");
        assert!(parse_next(source).is_err(), "{source}");
    }
}

#[test]
fn pattern_bindings_preserve_closure_scope() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("head", Value::Int(100));
    let _ = env.insert("tail", Value::Int(200));
    let _ = env.insert("offset", Value::Int(10));
    let _ = env.insert("rows", engine.evaluate("[[1, 2, 3]]", &Env::new()).unwrap());
    let closure = engine.evaluate(
        "fn -> [head + tail.sum() + offset for [head, *tail] in rows]", &env,
    ).unwrap();
    let Value::Func(function) = &closure else { panic!("expected a closure") };
    let Function::User(function) = function.as_ref() else { panic!("expected a user closure") };
    assert!(!function.captures.contains_key("head"));
    assert!(!function.captures.contains_key("tail"));
    assert!(function.captures.contains_key("rows"));
    assert!(function.captures.contains_key("offset"));
    assert_eq!(closure.call(&[], &mut engine, &Env::new()).unwrap(),
        Value::list(vec![Value::Int(16)].into()));

    for (source, expected) in [
        ("let fs = [fn -> [head, tail] for [head, *tail] in [[1, 2], [3, 4, 5]]] for [fs[0](), fs[1]()]", "[[1, [2]], [3, [4, 5]]]"),
        ("(fn [head, *tail] -> fn -> [head, tail])([1, 2, 3])()", "[1, [2, 3]]"),
        ("let f = let [head, *tail] = [1, 2, 3] for fn -> tail for f()", "[2, 3]"),
        ("let tail = 99 for [[tail for [head, *tail] in [[1, 2]]], tail]", "[[[2]], 99]"),
    ] {
        let expected = engine.evaluate(expected, &env).unwrap();
        assert_eq!(engine.evaluate(source, &env).unwrap(), expected, "{source}");
    }
    assert_eq!(env.get("tail"), Some(&Value::Int(200)));
}

#[test]
fn pattern_formatting_and_serialization_preserve_bindings() {
    for source in [
        "let [head, *tail, last] = [1, 2, 3] for tail",
        "(fn [head, [*tail]] -> tail)([1, [2, 3]])",
        "[tail for head, *tail in [[1, 2, 3]]]",
        "[prefix for *prefix, last in [[1, 2, 3]]]",
        "[tail for [head, [*tail]] in [[1, [2, 3]]]]",
        "{key: tail for key, [head, *tail] in {'a': [1, 2]}}",
    ] {
        let ast = Parser::new(Tokenizer::new(source).tokenize().unwrap()).parse().unwrap();
        let rendered = ast.to_string();
        assert_eq!(Parser::new(Tokenizer::new(&rendered).tokenize().unwrap()).parse().unwrap(), ast);
        let (partial, end) = parse_next(&format!("{source}, @suffix")).unwrap();
        assert_eq!(partial, ast);
        assert_eq!(end, source.chars().count());
        let json = serde_json::to_string(&ExprSerializer::try_from(&ast).unwrap()).unwrap();
        let restored = Expr::try_from(serde_json::from_str::<ExprSerializer>(&json).unwrap()).unwrap();
        assert_eq!(restored, ast);
        let mut engine = engine();
        assert_eq!(engine.evaluate(&restored.to_string(), &Env::new()).unwrap(),
            engine.evaluate(source, &Env::new()).unwrap());
    }

    // Saved comprehensions with plain name targets keep their shape.
    let saved = serde_json::json!({"ListComprehension": {
        "value": {"Variable": "a"},
        "comprehension": {
            "targets": ["a", "b"],
            "iterable": {"List": [{"List": [{"Literal": {"Int": 1}}, {"Literal": {"Int": 2}}]}]},
            "filter": null
        }
    }});
    let restored = Expr::try_from(serde_json::from_value::<ExprSerializer>(saved.clone()).unwrap()).unwrap();
    assert_eq!(serde_json::to_value(ExprSerializer::try_from(&restored).unwrap()).unwrap(), saved);
    assert_eq!(engine().evaluate(&restored.to_string(), &Env::new()).unwrap(),
        Value::list(vec![Value::Int(1)].into()));
}

#[test]
fn lexical_errors_have_kinds_and_character_positions() {
    use crate::err::LexError;

    for (source, position, kind) in [
        ("é + @", 4, LexError::UnexpectedCharacter('@')),
        ("?", 0, LexError::LoneQuestionMark),
        ("0x", 2, LexError::MissingDigits { radix: 16 }),
        ("0b102", 4, LexError::InvalidDigit { radix: 2 }),
        ("'abc", 0, LexError::UnterminatedString),
        ("'abc\\", 4, LexError::IncompleteEscape),
        ("'\\u12", 1, LexError::IncompleteEscape),
        ("'a\\u12'", 2, LexError::IncompleteEscape),
        ("c'ab'", 0, LexError::InvalidChar { literal: "ab".into() }),
        ("1 + c''", 4, LexError::InvalidChar { literal: String::new() }),
    ] {
        let error = Tokenizer::new(source).tokenize().unwrap_err();
        assert_eq!(error, Error::Lexical { position, kind }, "{source}");
    }

    assert!(matches!(
        parse_next("a + @").unwrap_err(),
        Error::Lexical {
            position: 4,
            kind: LexError::UnexpectedCharacter('@')
        }
    ));
    assert_eq!(parse_next("a, @").unwrap().1, 1);
}

#[test]
fn syntax_errors_survive_formula_context() {
    use crate::err::SyntaxError;

    let error = engine().evaluate("(1", &Env::new()).unwrap_err();
    assert_eq!(
        error.without_context(),
        &Error::Syntax {
            token_index: 2,
            kind: SyntaxError::ExpectedToken {
                expected: Token::RightParen,
                found: Token::End
            },
        }
    );
    let report = format!("{error:#}");
    assert!(report.contains("Syntax error"));
    assert!(report.contains("RightParen"));

    assert_eq!(
        parse_next("a +").unwrap_err(),
        Error::Syntax {
            token_index: 2,
            kind: SyntaxError::ExpectedExpression { found: Token::End },
        }
    );
    assert!(matches!(
        validate_formula_syntax("fn x, x -> x").unwrap_err().without_context(),
        Error::Syntax { kind: SyntaxError::DuplicateBinding { name }, .. } if name == "x"
    ));
    assert!(matches!(
        validate_formula_syntax("1, 2")
            .unwrap_err()
            .without_context(),
        Error::Syntax {
            kind: SyntaxError::TrailingToken {
                found: Token::Comma
            },
            ..
        }
    ));
}

#[test]
fn evaluation_errors_are_matchable_without_parsing_messages() {
    let mut engine = engine();
    let env = Env::new();
    assert!(matches!(
        engine
            .evaluate("int([])", &env)
            .unwrap_err()
            .without_context(),
        Error::Type(_)
    ));
    assert!(matches!(
        engine
            .evaluate("1 / 0", &env)
            .unwrap_err()
            .without_context(),
        Error::Arithmetic(ArithmeticError::DivisionByZero(_))
    ));
    assert!(matches!(
        engine
            .evaluate("pow(2, 63)", &env)
            .unwrap_err()
            .without_context(),
        Error::Arithmetic(ArithmeticError::Overflow(_))
    ));
    assert!(matches!(
        engine
            .evaluate("pow(-1, 0.5)", &env)
            .unwrap_err()
            .without_context(),
        Error::Arithmetic(ArithmeticError::NumericDomain(_))
    ));
    assert!(matches!(
        engine
            .evaluate("range(0, 1, 0)", &env)
            .unwrap_err()
            .without_context(),
        Error::InvalidArgument(_)
    ));
    assert!(matches!(
        engine.evaluate("error('custom failure')", &env).unwrap_err().without_context(),
        Error::User(message) if message == "custom failure"
    ));
    assert!(matches!(
        engine.evaluate("missing_name", &env).unwrap_err().without_context(),
        Error::Lookup(LookupError::UnknownVariable { name, .. }) if name.as_ref() == "missing_name"
    ));
    assert!(matches!(
        engine
            .evaluate("{}.missing", &env)
            .unwrap_err()
            .without_context(),
        Error::Lookup(LookupError::UnknownMember { .. })
    ));
    assert!(matches!(
        engine.evaluate("{}.getpath('missing')", &env).unwrap_err().without_context(),
        Error::Lookup(LookupError::UnknownKey { key }) if key == "missing"
    ));
    assert_eq!(
        engine
            .evaluate("[1][-2]", &env)
            .unwrap_err()
            .without_context(),
        &Error::Lookup(LookupError::IndexOutOfBounds {
            index: -2,
            length: 1
        })
    );
}

#[test]
fn arity_errors_report_the_accepted_and_actual_counts() {
    use crate::err::ArgumentCount;

    for (source, expected, actual) in [
        ("abs()", ArgumentCount::Exactly(1), 0),
        ("(fn x -> x)()", ArgumentCount::AtLeast(1), 0),
        (
            "round(1, 2, 3)",
            ArgumentCount::Between { min: 1, max: 2 },
            3,
        ),
        ("range()", ArgumentCount::Between { min: 1, max: 3 }, 0),
        ("[1].tryget()", ArgumentCount::Between { min: 2, max: 3 }, 1),
        (
            "[1].pop(0, 1)",
            ArgumentCount::Between { min: 1, max: 2 },
            3,
        ),
    ] {
        let error = engine().evaluate(source, &Env::new()).unwrap_err();
        let Error::Arity {
            expected: accepted,
            actual: supplied,
            ..
        } = error.without_context()
        else {
            panic!("{source}: {error:#}");
        };
        assert_eq!(*accepted, expected, "{source}");
        assert_eq!(*supplied, actual, "{source}");
    }
}

#[test]
fn numeric_conversion_errors_preserve_standard_sources() {
    use std::error::Error as _;
    use std::num::{IntErrorKind, ParseFloatError, ParseIntError};

    let error = Value::String("invalid".into()).to_i64().unwrap_err();
    assert!(matches!(&error, Error::Conversion(ConversionError::InvalidInteger { .. })));
    let source = error
        .source()
        .unwrap()
        .downcast_ref::<ParseIntError>()
        .unwrap();
    assert_eq!(source.kind(), &IntErrorKind::InvalidDigit);

    let error = Value::String("invalid".into()).to_f64().unwrap_err();
    assert!(matches!(&error, Error::Conversion(ConversionError::InvalidFloat { .. })));
    assert!(error.source().unwrap().is::<ParseFloatError>());

    let error = parse_next("999999999999999999999999").unwrap_err();
    assert!(matches!(
        &error,
        Error::Lexical {
            kind: crate::err::LexError::InvalidInteger { .. },
            ..
        }
    ));
    let source = error
        .source()
        .unwrap()
        .downcast_ref::<ParseIntError>()
        .unwrap();
    assert_eq!(source.kind(), &IntErrorKind::PosOverflow);
}

/// A deserialized built-in is looked up by name when it is called, not when it is read: an
/// unknown name deserializes, and calling it fails with a typed error.
#[test]
fn unknown_builtins_fail_when_called() {
    let function = Function::try_from(FunctionSerializer::Builtin { namespace: Vec::new(), name: "missing_builtin".into(), ty: None }).unwrap();
    assert!(matches!(&function, Function::Deferred { namespace, name, ty: None } if namespace.is_empty() && name.as_ref() == "missing_builtin"));
    let value = serde_json::from_str::<Value>(r#"{"Func":{"Builtin":{"name":"missing_builtin","ty":null}}}"#).unwrap();
    let mut env = Env::new();
    let _ = env.insert("f", value);
    let error = engine().evaluate("f(1)", &env).unwrap_err();
    assert!(
        matches!(error.without_context(), Error::Registry(RegistryError::MissingBuiltin { name, .. }) if name.as_ref() == "missing_builtin"),
        "{error:#}"
    );
    // A known name resolves to the built-in.
    let value = serde_json::from_str::<Value>(r#"{"Func":{"Builtin":{"name":"abs","ty":null}}}"#).unwrap();
    let _ = env.insert("f", value);
    assert_eq!(engine().evaluate("f(-2)", &env).unwrap(), Value::Int(2));
}

#[test]
fn parse_next_stops_at_expression_boundary() {
    for (source, expected, end) in [
        ("a*a+3, b+5", "a*a+3", 5),
        ("a*a+3", "a*a+3", 5),
        ("  a + 3  , b", "a + 3", 7),
        ("a  \n", "a", 1),
        ("a b+5", "a", 1),
        ("a)", "a", 1),
        ("a; trailing text", "a", 1),
        ("a, 'unterminated", "a", 1),
        ("a @", "a", 1),
        ("a not something", "a", 1),
        ("a not @", "a", 1),
        ("é + '猫', rest", "é + '猫'", 10),
        ("'😀'  ", "'😀'", 6),
    ] {
        let (expression, position) = parse_next(source).unwrap();
        let expected = Parser::new(Tokenizer::new(expected).tokenize().unwrap())
            .parse()
            .unwrap();
        assert_eq!(expression, expected, "{source}");
        assert_eq!(position, end, "{source}");
    }
}

#[test]
fn parse_next_preserves_nested_expressions_and_continuations() {
    for source in [
        "f(a, [1, 2], {'key': 3}).key[0:2] + 4",
        "(a + b) * 3",
        "a if b not in [1, 2] else c ?? d",
        "let x = 1, y = 2 for x + y",
        "fn x, y -> x + y",
        "[x + 1 for x in [1, 2] if x > 0]",
        "{'key': x for x in [1, 2]}",
        "2d6",
        "2d6 + 1d4 * 2",
        "0xff + 0b10 + #ab",
        "'a, b' + 'c'",
    ] {
        let expected = Parser::new(Tokenizer::new(source).tokenize().unwrap())
            .parse()
            .unwrap();
        let (expression, end) = parse_next(&format!("{source}, @invalid suffix")).unwrap();
        assert_eq!(expression, expected, "{source}");
        assert_eq!(end, source.chars().count(), "{source}");
    }
}

#[test]
fn parse_next_rejects_invalid_expressions() {
    for source in [
        "", "   ", ", a", "@", "a +", "a +, b", "a + @", "a(",
        "a.", "a[1", "(a + b", "[1,] +", "{'a':}", "a if b",
        "a not in", "fn x ->", "let x = 1 for", "'unterminated",
        "0x", "0b102", "99999999999999999999999999999", "a + 'unterminated",
    ] {
        assert!(parse_next(source).is_err(), "{source:?}");
    }
}

#[test]
fn let_expressions_work_as_operator_operands() {
    let mut engine = engine();
    let env = Env::new();
    for (prefix, value, expected) in [
        ("1==", "1", Value::Bool(true)),
        ("1!=", "2", Value::Bool(true)),
        ("1<", "2", Value::Bool(true)),
        ("1<=", "1", Value::Bool(true)),
        ("2>", "1", Value::Bool(true)),
        ("2>=", "2", Value::Bool(true)),
        ("1 in ", "[1, 2]", Value::Bool(true)),
        ("3 not in ", "[1, 2]", Value::Bool(true)),
        ("1+", "2", Value::Int(3)),
        ("4-", "2", Value::Int(2)),
        ("3*", "2", Value::Int(6)),
        ("4/", "2", Value::Float(2.0)),
        ("5//", "2", Value::Int(2)),
        ("5%", "2", Value::Int(1)),
        ("1|", "2", Value::Int(3)),
        ("3^", "2", Value::Int(1)),
        ("3&", "2", Value::Int(2)),
        ("1<<", "2", Value::Int(4)),
        ("8>>", "2", Value::Int(2)),
        ("8>>>", "2", Value::Int(2)),
        ("True and ", "2", Value::Int(2)),
        ("True&&", "2", Value::Int(2)),
        ("False or ", "2", Value::Int(2)),
        ("False||", "2", Value::Int(2)),
        ("False xor ", "True", Value::Bool(true)),
        ("null??", "2", Value::Int(2)),
        ("not ", "False", Value::Bool(true)),
        ("!", "False", Value::Bool(true)),
        ("+", "2", Value::Int(2)),
        ("-", "2", Value::Int(-2)),
        ("~", "2", Value::Int(-3)),
    ] {
        for spacing in ["", " "] {
            let source = format!("{prefix}{spacing}let x = {value} for x");
            assert_eq!(
                engine.evaluate(&source, &env).unwrap_or_else(|error| panic!("{source}: {error:#}")),
                expected,
                "{source}",
            );
        }
    }
}

#[test]
fn keyword_operands_preserve_scope_precedence_and_expression_boundaries() {
    for (source, grouped) in [
        ("1 < let x = 2 for x + 3", "1 < (let x = 2 for x + 3)"),
        ("2 * let x = 3 for x + 4", "2 * (let x = 3 for x + 4)"),
        ("-let x = 2 for x + 3", "-(let x = 2 for x + 3)"),
        ("0 < 1 < let x = 2 for x", "0 < 1 < (let x = 2 for x)"),
        ("1 < let x = 2 for x < 3", "1 < (let x = 2 for x < 3)"),
        ("null ?? fn x -> x + 1", "null ?? (fn x -> x + 1)"),
        ("False or fn -> 2", "False or (fn -> 2)"),
        ("True and fn -> 2", "True and (fn -> 2)"),
        ("null != fn -> 2", "null != (fn -> 2)"),
        ("!fn -> 2", "!(fn -> 2)"),
        ("1 if let x = True for x else 2", "1 if (let x = True for x) else 2"),
        ("[x for x in let xs = [1, 2] for xs]", "[x for x in (let xs = [1, 2] for xs)]"),
        ("[x for x in [1, 2] if let y = 1 for x > y]", "[x for x in [1, 2] if (let y = 1 for x > y)]"),
    ] {
        let expected = Parser::new(Tokenizer::new(grouped).tokenize().unwrap()).parse().unwrap();
        let actual = Parser::new(Tokenizer::new(source).tokenize().unwrap()).parse().unwrap();
        assert_eq!(actual, expected, "{source}");
        let (partial, end) = parse_next(&format!("{source}, @suffix")).unwrap();
        assert_eq!(partial, expected, "{source}");
        assert_eq!(end, source.chars().count(), "{source}");
        let rendered = actual.to_string();
        assert_eq!(Parser::new(Tokenizer::new(&rendered).tokenize().unwrap()).parse().unwrap(), actual, "{rendered}");
    }

    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("x", Value::Int(10));
    assert_eq!(engine.evaluate("x + let x = 2, y = x + 1 for x * y", &env).unwrap(), Value::Int(16));
    assert_eq!(env.get("x"), Some(&Value::Int(10)));
    assert!(env.get("y").is_none());
    assert_eq!(engine.evaluate("(null ?? fn x -> x + 1)(2)", &env).unwrap(), Value::Int(3));
    assert_eq!(engine.evaluate("True or let x = missing for x", &env).unwrap(), Value::Bool(true));
    assert_eq!(engine.evaluate("{'let': 1, 'fn': 2}.let + {'fn': 2}.fn", &env).unwrap(), Value::Int(3));
}

#[test]
fn incomplete_keyword_operands_are_syntax_errors() {
    use crate::err::SyntaxError;

    for source in ["1 < let", "1 + let x = 2 for", "null ?? fn", "True and fn x ->"] {
        let error = parse_next(source).unwrap_err();
        assert!(matches!(error, Error::Syntax {
            kind: SyntaxError::ExpectedBinding { .. } | SyntaxError::ExpectedExpression { .. },
            ..
        }), "{source}: {error}");
        assert!(validate_formula_syntax(source).is_err(), "{source}");
    }
}

/// Creates the deterministic formula engine used by parser and evaluator tests.
fn engine() -> Engine {
    Engine::new(Some(1))
}

// Verifies that arithmetic and floor division.
#[test]
fn arithmetic_and_floor_division() {
    let mut engine = engine();
    let env = Env::new();
    assert_eq!(
        engine.evaluate("2 + 3 * 4", &env).unwrap(),
        Value::Int(14)
    );
    assert_eq!(
        engine.evaluate("-5 // 2", &env).unwrap(),
        Value::Int(-3)
    );
}

// Verifies that python ternary and membership.
#[test]
fn python_ternary_and_membership() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("chance", Value::Int(3));
    let _ = env.insert(
        "traits",
        Value::list(vec![Value::String("danger".into())].into()),
    );
    assert_eq!(
        engine
            .evaluate("'or' if chance >= 2 else 'blanc'", &env)
            .unwrap(),
        Value::String("or".into())
    );
    assert_eq!(
        engine.evaluate("'danger' in traits", &env).unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        engine
            .evaluate("(fn value -> value in traits)('danger')", &env)
            .unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        engine.evaluate("'safe' not in traits", &env).unwrap(),
        Value::Bool(true)
    );

    let membership = Parser::new(
        Tokenizer::new("'danger' in traits")
            .tokenize()
            .unwrap(),
    )
    .parse()
    .unwrap();
    let non_membership = Parser::new(
        Tokenizer::new("'safe' not in traits")
            .tokenize()
            .unwrap(),
    )
    .parse()
    .unwrap();
    assert!(membership.to_string().contains(" in "));
    assert!(non_membership.to_string().contains(" not in "));
}

// Verifies exponentiation with integral and fractional results.
#[test]
fn pow_function() {
    let mut engine = engine();
    let env = Env::new();
    assert_eq!(
        engine.evaluate("pow(2, 10)", &env).unwrap(),
        Value::Int(1024)
    );
    assert_eq!(
        engine.evaluate("pow(9, 0.5)", &env).unwrap(),
        Value::Float(3.0)
    );
    assert_eq!(
        engine.evaluate("pow(2, -2)", &env).unwrap(),
        Value::Float(0.25)
    );
    assert!(engine.evaluate("pow(-1, 0.5)", &env).is_err());
}

#[test]
fn logical_aliases_preserve_values_and_short_circuiting() {
    let mut engine = engine();
    let env = Env::new();
    for (source, expected) in [
        ("False && (1 / 0)", Value::Bool(false)),
        ("True || (1 / 0)", Value::Bool(true)),
        ("0 && missing", Value::Int(0)),
        ("7 || missing", Value::Int(7)),
        ("2 && 3", Value::Int(3)),
        ("0 || 3", Value::Int(3)),
        ("'' || 'Anonymous'", Value::String("Anonymous".into())),
        ("0 or 2 && 3", Value::Int(3)),
        ("0 || 2 and 3", Value::Int(3)),
        ("1 || 0 && missing", Value::Int(1)),
        ("1 & 3 && 0 | 4", Value::Int(4)),
        ("'&& || ! xor'", Value::String("&& || ! xor".into())),
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), expected, "{source}");
    }
    for source in ["True && missing", "False || missing", "True &&& False", "True ||| False"] {
        assert!(engine.evaluate(source, &env).is_err(), "{source}");
    }
}

#[test]
fn logical_negation_precedence_and_format_roundtrip() {
    let mut engine = engine();
    let env = Env::new();
    for (source, expected) in [
        ("!2 == 1", false),
        ("not 2 == 1", true),
        ("!(2 == 1)", true),
        ("!!2", true),
        ("!None", true),
        ("![]", true),
        ("![False][0]", true),
        ("2 != 1 && !False", true),
        ("not 2 in [2]", false),
        ("2 not in [1]", true),
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), Value::Bool(expected), "{source}");
        let ast = Parser::new(Tokenizer::new(source).tokenize().unwrap()).parse().unwrap();
        assert_eq!(engine.evaluate(&ast.to_string(), &env).unwrap(), Value::Bool(expected), "formatted {source}");
    }
}

#[test]
fn logical_xor_truthiness_precedence_and_evaluation() {
    let mut engine = engine();
    let env = Env::new();
    for (source, expected) in [
        ("False xor False", false),
        ("False xor True", true),
        ("True xor False", true),
        ("True xor True", false),
        ("2 xor 3", false),
        ("[] xor 'present'", true),
        ("True xor True xor True", true),
        ("True or False xor True", true),
        ("True || False xor True", true),
        ("True xor True and False", true),
        ("True xor True && False", true),
        ("2 == 2 xor 3 == 4", true),
        ("not True xor True", true),
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), Value::Bool(expected), "{source}");
        let ast = Parser::new(Tokenizer::new(source).tokenize().unwrap()).parse().unwrap();
        let serialized = serde_json::to_string(&ExprSerializer::try_from(&ast).unwrap()).unwrap();
        let restored = Expr::try_from(serde_json::from_str::<ExprSerializer>(&serialized).unwrap()).unwrap();
        assert_eq!(engine.evaluate(&restored.to_string(), &env).unwrap(), Value::Bool(expected), "roundtrip {source}");
    }
    for source in ["True xor missing", "False xor missing", "let xor = 1 for xor", "fn xor -> xor"] {
        assert!(engine.evaluate(source, &env).is_err(), "{source}");
    }
    // Different predicates expose operand order; the next roll exposes extra evaluations.
    for seed in 0..16 {
        let mut actual = Engine::new(Some(seed));
        let mut reference = Engine::new(Some(seed));
        let left = reference.evaluate("dice(1, 6) > 2", &env).unwrap().truthy();
        let right = reference.evaluate("dice(1, 6) > 4", &env).unwrap().truthy();
        assert_eq!(actual.evaluate("dice(1, 6) > 2 xor dice(1, 6) > 4", &env).unwrap(), Value::Bool(left != right));
        assert_eq!(actual.evaluate("dice(1, 6)", &env).unwrap(), reference.evaluate("dice(1, 6)", &env).unwrap());
    }
}

#[test]
fn hash_hex_literals_match_hex_prefix() {
    let mut engine = engine();
    let env = Env::new();
    for digits in [
        "0",
        "f",
        "FFF",
        "12aBcD",
        "0000FF",
        "2d6",
        "7FFFFFFFFFFFFFFF",
    ] {
        let hash = format!("#{digits}");
        let hex = format!("0x{digits}");
        assert_eq!(
            Tokenizer::new(&hash).tokenize().unwrap(),
            Tokenizer::new(&hex).tokenize().unwrap()
        );
        assert_eq!(
            engine.evaluate(&hash, &env).unwrap(),
            engine.evaluate(&hex, &env).unwrap()
        );
    }
    assert_eq!(
        engine.evaluate("(#123456 >> 8) & #FF", &env).unwrap(),
        Value::Int(0x34)
    );
    assert_eq!(
        engine.evaluate("-#FF + #100", &env).unwrap(),
        Value::Int(1)
    );
    assert_eq!(
        engine.evaluate("${#FFFFFF}", &env).unwrap(),
        Value::Int(0xFFFFFF)
    );
    assert_eq!(
        engine.evaluate("'#123456'", &env).unwrap(),
        Value::String("#123456".into())
    );
    assert_eq!(
        engine.format("value=${#FF}".into(), &env).unwrap().as_ref(),
        "value=255"
    );
}

#[test]
fn hash_hex_literals_reject_invalid_digits_and_overflow() {
    let mut engine = engine();
    for digits in [
        "",
        "G",
        "12G4",
        "FF_FF",
        "8000000000000000",
        "FFFFFFFFFFFFFFFF",
        "0x10",
    ] {
        for prefix in ["#", "0x"] {
            let source = format!("{prefix}{digits}");
            assert!(engine.evaluate(&source, &Env::new()).is_err(), "{source}");
        }
    }
    assert!(engine.evaluate("# FF", &Env::new()).is_err());
}

// Verifies bitwise operators, radix literals, and their precedence.
#[test]
fn bitwise_operators_and_radix_literals() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("flags", Value::Int(5));

    assert_eq!(
        engine.evaluate("0xF0 & 0b10101100", &env).unwrap(),
        Value::Int(0xA0)
    );
    assert_eq!(
        engine.evaluate("0o17 ^ 0b0011", &env).unwrap(),
        Value::Int(12)
    );
    assert_eq!(
        engine.evaluate("3 | 4 & 1", &env).unwrap(),
        Value::Int(3)
    );
    assert_eq!(
        engine.evaluate("flags & 0x04 != 0", &env).unwrap(),
        Value::Bool(true)
    );
    assert!(engine.evaluate("1.0 & 1", &env).is_err());
    assert!(engine.evaluate("0b102", &env).is_err());
}

/// Verifies named parameters, args, caller environment access, and function composition.
#[test]
fn user_defined_functions() {
    let mut functions: IndexMap<String, UserFunction> = IndexMap::new();
    let func = Parser::new(Tokenizer::new("'ready' if status == 'pending' else 'done' if status == 'ready' else status").tokenize().unwrap()).parse().unwrap();
    functions.insert(
        "advance_status".into(),
        UserFunction::new(Some(vec!["status".into()].into()), func.into()),
    );
    let func = Parser::new(Tokenizer::new("args.0 + args[1]").tokenize().unwrap()).parse().unwrap();
    functions.insert(
        "sum_args".into(),
        UserFunction::new(None, func.into()),
    );
    let func = Parser::new(Tokenizer::new("prefix + advance_status(status)").tokenize().unwrap()).parse().unwrap();
    functions.insert(
        "status_label".into(),
        UserFunction::new(Some(vec!["status".into()].into()), func.into()),
    );
    let functions = {
        let mut env = Env::new();
        for (name, value) in functions {
            let _ = env.insert(name, Value::Func(
                Function::User(
                    Closure::without_captures(value)
                ).into()
            ));
        }
        env.with_parent(&GLOBAL_ENV)
    };
    let mut engine = Engine::new(Some(1)).with_globals(functions);
    let mut env = Env::new();
    let _ = env.insert("prefix", Value::String("Status: ".into()));

    assert_eq!(
        engine.evaluate("advance_status('ready')", &env).unwrap(),
        Value::String("done".into())
    );
    assert_eq!(
        engine.evaluate("sum_args(4, 7)", &env).unwrap(),
        Value::Int(11)
    );
    assert_eq!(
        engine.evaluate("status_label('pending')", &env).unwrap(),
        Value::String("Status: ready".into())
    );
    assert!(engine.evaluate("advance_status()", &env).is_err());
}

/// Verifies that recursive user functions fail with a bounded call-chain error.
#[test]
fn user_function_recursion_is_bounded() {
    let mut functions: IndexMap<String, UserFunction> = IndexMap::new();
    let func = Parser::new(Tokenizer::new("loop()").tokenize().unwrap()).parse().unwrap();
    functions.insert(
        "loop".into(),
        UserFunction::new(None, func.into()),
    );
    let functions = {
        let mut env = Env::new();
        for (name, value) in functions {
            let _ = env.insert(name, Value::Func(
                Function::User(
                    Closure::without_captures(value)
                ).into()
            ));
        }
        env.with_parent(&GLOBAL_ENV)
    };
    let mut engine = Engine::new(Some(1)).with_globals(functions);
    let error = engine.evaluate("loop()", &Env::new()).unwrap_err();
    let error = format!("{error:#}");
    assert!(error.contains("function `loop`") || error.contains("Maximum function call depth"));
}

#[test]
fn builtin_and_mixed_recursion_share_the_call_limit() {
    fn reenter(_: &[Value], engine: &mut Engine, env: &Env) -> Result<Value> {
        engine.evaluate("reenter()", env)
    }

    let mut env = Env::new();
    let _ = env.insert("source", "eval(source)".into());
    let _ = env.insert("formatted", "${eval(formatted)}".into());
    let (name, function) = Value::func("reenter", reenter);
    let _ = env.insert(name, function);
    let mut engine = engine().with_max_rec(8);
    for (source, frame) in [
        ("eval(source)", "eval"),
        ("eval(formatted)", "eval"),
        ("let f = fn -> eval('f()') for f()", "fn()"),
        ("reenter()", "reenter"),
    ] {
        let error = engine.evaluate(source, &env).unwrap_err();
        let Error::Limit(LimitError::Recursion { limit, call_chain }) = error.without_context() else {
            panic!("expected recursion limit for {source}: {error:#}");
        };
        assert_eq!(*limit, 8);
        assert_eq!(call_chain.split(" -> ").count(), 9);
        assert!(call_chain.contains(frame), "{call_chain}");
        assert_eq!(engine.evaluate("abs(-7)", &env).unwrap(), Value::Int(7));
    }
}

#[test]
fn try_catches_recursive_eval_and_releases_call_frames() {
    let mut env = Env::new();
    let _ = env.insert("source", "eval(source)".into());
    let mut engine = engine().with_max_rec(4);
    for _ in 0..2 {
        assert_eq!(
            engine.evaluate("try(fn -> eval(source), fn e -> e.kind)", &env).unwrap(),
            Value::from("RecursionLimit")
        );
        assert_eq!(engine.evaluate("try(fn -> eval(source))", &env).unwrap(), Value::Null);
        assert_eq!(engine.evaluate("(fn -> abs(-7))()", &env).unwrap(), Value::Int(7));
    }
}

#[test]
fn call_limit_counts_each_active_function_once_and_recovers_from_errors() {
    let env = Env::new();
    let mut engine = engine().with_max_rec(1);
    assert_eq!(engine.evaluate("(fn -> 7)()", &env).unwrap(), Value::Int(7));
    assert_eq!(engine.evaluate("abs(-7)", &env).unwrap(), Value::Int(7));
    let error = engine.evaluate("(fn -> abs(-7))()", &env).unwrap_err();
    assert!(matches!(error.without_context(), Error::Limit(LimitError::Recursion { limit: 1, .. })));
    for source in ["abs()", "(fn x -> x)()", "(fn [x] -> x)([])", "(fn -> missing)()"] {
        assert!(engine.evaluate(source, &env).is_err(), "{source}");
        assert_eq!(engine.evaluate("(fn -> 7)()", &env).unwrap(), Value::Int(7));
    }

    let mut engine = engine.with_max_rec(0);
    assert_eq!(engine.evaluate("7", &env).unwrap(), Value::Int(7));
    for source in ["abs(-7)", "(fn -> 7)()"] {
        let error = engine.evaluate(source, &env).unwrap_err();
        assert!(matches!(error.without_context(), Error::Limit(LimitError::Recursion { limit: 0, .. })));
    }
}

#[test]
fn sequential_callbacks_do_not_accumulate_call_depth() {
    let mut engine = engine().with_max_rec(2);
    assert_eq!(
        engine.evaluate("range(100).map(fn value -> value + 1).sum()", &Env::new()).unwrap(),
        Value::Int(5050)
    );
}

/// Verifies anonymous function parsing, ordinary value dispatch, and extra arguments.
#[test]
fn anonymous_functions_are_first_class_values() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("offset", Value::Int(3));
    assert_eq!(
        engine
            .evaluate("(fn value -> value + offset)(4, 99)", &env)
            .unwrap(),
        Value::Int(7)
    );
    assert_eq!(
        engine
            .evaluate(
                "let add = fn left, right -> left + right for add(2, 5)",
                &env
            )
            .unwrap(),
        Value::Int(7)
    );
    assert!(engine
        .evaluate("(fn left, right -> left + right)(2)", &env)
        .is_err());
}

/// A type error identifies the offending value, the contract it violated, and every
/// formula/function layer crossed while it bubbled up.
#[test]
fn nested_call_errors_keep_value_reason_and_context_chain() {
    let mut engine = engine();
    let error = engine
        .evaluate("(fn value -> int(value))([1, 2])", &Env::new())
        .unwrap_err();
    let chain = error
        .chain()
        .map(|cause| cause.to_string())
        .collect::<Vec<_>>();
    let report = chain.join("\n");

    assert!(report.contains("[1, 2] (type list)"));
    assert!(report.contains("only int, float, bool"));
    assert!(report.contains("Conversion to `int`"));
    assert!(report.contains("In fn(value)"));
    assert!(report.contains("Call `int`"));
    assert!(report.contains("Error in formula"));
    assert!(chain.len() >= 6, "error chain too short: {report}");
}

/// Unknown-name diagnostics explain the lookup failure and expose useful visible names.
#[test]
fn unknown_name_errors_list_visible_bindings() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("settings", Value::Null);
    let error = engine.evaluate("setings", &env).unwrap_err();
    let report = format!("{error:#}");

    assert!(report.contains("Unknown name `setings`"));
    assert!(report.contains("no variable with this name"));
}

/// Verifies that returned functions retain outer parameters after their caller returns.
#[test]
fn nested_functions_capture_outer_bindings() {
    let mut engine = engine();
    let env = Env::new();

    assert_eq!(
        engine
            .evaluate("(fn x -> fn y -> x + y)(2)(3)", &env)
            .unwrap(),
        Value::Int(5)
    );
    assert_eq!(
        engine
            .evaluate(
                "let offset = 4 for (fn -> fn value -> value + offset)()(3)",
                &env,
            )
            .unwrap(),
        Value::Int(7)
    );
    assert_eq!(
        engine
            .evaluate(
                "let funcs = [fn -> value for value in [2, 5]] for funcs[0]() + funcs[1]()",
                &env,
            )
            .unwrap(),
        Value::Int(7)
    );
}

/// Referenced local values are snapshots, independent of the calling environment.
#[test]
fn closures_capture_only_referenced_lexical_values() {
    let mut engine = engine();
    let mut creation_env = Env::new();
    let _ = creation_env.insert("used", Value::Int(4));
    let _ = creation_env.insert("unused", Value::Int(99));
    let _ = creation_env.insert("label", Value::String("original".into()));
    let _ = creation_env.insert("settings", engine.evaluate("{'enabled': true}", &Env::new()).unwrap());
    let closure = engine
        .evaluate("fn value -> [value, used, label, settings]", &creation_env)
        .unwrap();
    let Value::Func(function) = &closure else { panic!("expected a function") };
    let Function::User(function) = function.as_ref() else { panic!("expected a user function") };
    assert_eq!(
        function.captures.keys().map(|name| name.as_ref()).collect::<Vec<_>>(),
        vec!["used", "label", "settings"]
    );

    let mut call_env = Env::new();
    let _ = call_env.insert("used", Value::Int(100));
    let _ = call_env.insert("label", Value::String("replacement".into()));
    let _ = call_env.insert("settings", Value::Null);
    let expected = engine.evaluate("[7, 4, 'original', {'enabled': true}]", &Env::new()).unwrap();
    for env in [&call_env, &Env::new()] {
        assert_eq!(closure.clone().call(&[Value::Int(7)], &mut engine, env).unwrap(), expected);
    }
}

#[test]
fn closures_keep_snapshots_and_resolve_unbound_names() {
    let mut engine = engine();
    let mut creation_env = Env::new();
    let _ = creation_env.insert("current", Value::Int(3));
    let snapshot = engine.evaluate("let saved = current for fn -> saved", &creation_env).unwrap();
    let dynamic = engine.evaluate("fn -> current", &Env::new()).unwrap();
    let mut call_env = Env::new();
    let _ = call_env.insert("current", Value::Int(8));
    let _ = call_env.insert("saved", Value::Int(99));
    assert_eq!(snapshot.call(&[], &mut engine, &call_env).unwrap(), Value::Int(3));
    assert_eq!(dynamic.clone().call(&[], &mut engine, &call_env).unwrap(), Value::Int(8));
    assert!(matches!(
        dynamic.call(&[], &mut engine, &Env::new()).unwrap_err().without_context(),
        Error::Lookup(LookupError::UnknownVariable { name, .. }) if name.as_ref() == "current"
    ));
}

#[test]
fn serialized_closures_preserve_definition_and_captures() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("offset", Value::Int(5));
    let Value::Func(function) = engine.evaluate("fn value -> value + offset", &env).unwrap()
        else { panic!("expected a function") };
    let json = serde_json::to_value(FunctionSerializer::try_from(function.as_ref()).unwrap()).unwrap();
    let fields = json["User"].as_object().unwrap();
    assert_eq!(fields.len(), 2);
    assert!(fields.contains_key("definition"));
    assert!(fields.contains_key("captures"));
    let restored = Function::try_from(serde_json::from_value::<FunctionSerializer>(json).unwrap()).unwrap();
    assert_eq!(
        Value::Func(Arc::new(restored)).call(&[Value::Int(7)], &mut engine, &Env::new()).unwrap(),
        Value::Int(12)
    );
}

/// A closure captures the local bindings it reads, even one whose value equals a global's,
/// however the environment holding them was merged or flattened; it leaves the globals dynamic.
#[test]
fn closures_capture_local_bindings_equal_to_globals() {
    let values = IndexMap::from([("x".into(), Value::Int(1))]);
    let mut globals = Env::from_index_map(&values).unwrap();
    globals.insert("engine_only", Value::Int(3)).unwrap();
    let mut engine = Engine::new(None).with_globals(globals.with_parent(&GLOBAL_ENV));
    let local = Env::from_index_map(&values).unwrap();
    let captured = |engine: &mut Engine, env: &Env| -> Vec<String> {
        match engine.evaluate("fn -> x + engine_only + max(1, 2)", env).unwrap() {
            Value::Func(function) => match function.as_ref() {
                Function::User(closure) => closure.captures.keys().map(|name| name.to_string()).collect(),
                _ => unreachable!(),
            },
            _ => unreachable!(),
        }
    };
    assert!(captured(&mut engine, &Env::new()).is_empty());
    for env in [local.clone(), local.solidified(), Env::merge(&[&local]), Env::new().with_parent(&local)] {
        assert_eq!(captured(&mut engine, &env), ["x"]);
    }
    let mut shadowing = Env::new();
    shadowing.insert("engine_only", Value::Int(3)).unwrap();
    assert_eq!(captured(&mut engine, &shadowing), ["engine_only"]);
}

/// Verifies that globals remain global unless a lexical binding shadows their name.
#[test]
fn closures_distinguish_globals_from_lexical_shadows() {
    let mut engine = engine();
    let env = Env::new();
    let global_sum = engine.evaluate("fn -> sum([1, 2, 3])", &env).unwrap();

    let shadow = engine.evaluate("fn values -> 99", &env).unwrap();
    let mut shadow_env = Env::new();
    let _ = shadow_env.insert("sum", shadow);
    let captured_sum = engine
        .evaluate("fn -> sum([1, 2, 3])", &shadow_env)
        .unwrap();

    assert_eq!(
        global_sum.call(&[], &mut engine, &shadow_env).unwrap(),
        Value::Int(6)
    );
    assert_eq!(
        captured_sum.call(&[], &mut engine, &env).unwrap(),
        Value::Int(99)
    );

    let mut initial_globals = Env::new();
    let _ = initial_globals.insert("scale", Value::Int(2));
    engine = engine.with_globals(initial_globals.with_parent(&GLOBAL_ENV));
    let global_scale = engine.evaluate("fn -> scale", &Env::new()).unwrap();

    // Even an equal-valued local binding is a lexical shadow.
    let mut local_env = Env::new();
    let _ = local_env.insert("scale", Value::Int(2));
    let captured_scale = engine.evaluate("fn -> scale", &local_env).unwrap();

    let mut current_globals = Env::new();
    let _ = current_globals.insert("scale", Value::Int(3));
    engine = engine.with_globals(current_globals.with_parent(&GLOBAL_ENV));
    assert_eq!(global_scale.call(&[], &mut engine, &local_env).unwrap(), Value::Int(3));
    assert_eq!(captured_scale.call(&[], &mut engine, &Env::new()).unwrap(), Value::Int(2));
}

/// Verifies receiver insertion, higher-order list helpers, and stored-member precedence.
#[test]
fn registered_methods_and_higher_order_helpers() {
    let mut engine = engine();
    let env = Env::new();

    assert_eq!(
        engine
            .evaluate("[1, 2, 3].map(fn value -> value * 2)", &env)
            .unwrap(),
        Value::list(vec![Value::Int(2), Value::Int(4), Value::Int(6)].into())
    );
    assert_eq!(
        engine
            .evaluate("[1, 2, 3, 4].filter(fn value -> value % 2 == 0)", &env)
            .unwrap(),
        Value::list(vec![Value::Int(2), Value::Int(4)].into())
    );
    assert_eq!(
        engine
            .evaluate("[1, 2, 3].cumul(fn total, value -> total + value)", &env)
            .unwrap(),
        Value::list(vec![Value::Int(1), Value::Int(3), Value::Int(6)].into())
    );
    assert_eq!(
        engine
            .evaluate("[2, 3].apply(fn left, right -> left * right)", &env)
            .unwrap(),
        Value::Int(6)
    );
    assert_eq!(
        engine
            .evaluate("{'map': fn value -> value + 1}.map(4)", &env)
            .unwrap(),
        Value::Int(5)
    );
}

/// Verifies that built-ins are supplied as a parent without explicit environment setup.
#[test]
fn builtins_are_ordinary_global_values() {
    let mut engine = engine();
    let env = Env::new();
    assert_eq!(
        engine.evaluate("sum([1, 2, 3])", &env).unwrap(),
        Value::Int(6)
    );
    assert_eq!(
        engine
            .evaluate("apply(fn left, right -> left - right, [7, 2])", &env)
            .unwrap(),
        Value::Int(5)
    );
}

// Verifies detection of dynamic text substitutions.
#[test]
fn formula_substitution_detection() {
    assert!(has_formula_substitution("$destination"));
    assert!(has_formula_substitution("section_${number}"));
    assert!(!has_formula_substitution("plain_text"));
    assert!(!has_formula_substitution("$$destination"));
    assert!(!has_formula_substitution("costs $5"));
    assert!(has_formula_substitution("unclosed ${"));
}

// Verifies that formatting and escaped dollar.
#[test]
fn formatting_and_escaped_dollar() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("name", Value::String("Violet".into()));
    let _ = env.insert("count", Value::Int(7));
    assert_eq!(
        engine
            .format("$name has ${count + 1} items and $$3.".into(), &env)
            .unwrap(),
        "Violet has 8 items and $3.".into()
    );
}

// `format`, `compile_fmt` and `split_fmt_str` share one scanner, so they agree on every
// format string whose names are all defined.
#[test]
fn format_compile_fmt_and_split_fmt_str_agree() {
    let mut engine = engine();
    let mut env = Env::new();
    env.insert("x", Value::Int(5)).unwrap();
    env.insert("name", Value::String("Violet".into())).unwrap();
    env.insert("items", Value::list(List::from([Value::String("a".into())]))).unwrap();
    let cases = [
        ("plain text", "plain text"),
        ("", ""),
        ("a ${\"}\"} b", "a } b"),
        ("${ {'k': x}['k'] } and ${'{'}", "5 and {"),
        ("cost: $$5, x=$x", "cost: $5, x=5"),
        ("$5 and $ alone", "$5 and $ alone"),
        ("$name.upper() is $int", "Violet.upper() is int"),
        ("${$x + 1}", "6"),
        ("list: $items", "list: [\"a\"]"),
        ("é ${x} ü", "é 5 ü"),
    ];
    for (text, expected) in cases {
        assert_eq!(engine.format(text.into(), &env).unwrap().as_ref(), expected, "format {text:?}");
        let compiled = compile_fmt(text).unwrap();
        assert_eq!(engine.evalexpr(&compiled, &env).unwrap().display_raw(), expected, "compile_fmt {text:?}");
        let split = split_fmt_str(text).unwrap();
        assert_eq!(engine.resolve_formula(&split, &env).unwrap().display_raw(), expected, "split_fmt_str {text:?}");
    }
}

// `format` keeps what it cannot substitute; compiled formats report it.
#[test]
fn compiled_formats_are_strict_where_format_is_lenient() {
    let mut engine = engine();
    let env = Env::new();
    assert_eq!(engine.format("hi $bob".into(), &env).unwrap().as_ref(), "hi $bob");
    let compiled = compile_fmt("hi $bob").unwrap();
    assert!(matches!(
        engine.evalexpr(&compiled, &env).unwrap_err().without_context(),
        Error::Lookup(LookupError::UnknownVariable { .. })
    ));

    assert_eq!(engine.format("${1} and ${".into(), &env).unwrap().as_ref(), "1 and ${");
    assert!(matches!(compile_fmt("${1} and ${"), Err(Error::UnclosedFormula)));
    assert!(matches!(split_fmt_str("${1} and ${"), Err(Error::UnclosedFormula)));
}

// Text without substitutions comes back as the same allocation.
#[test]
fn format_returns_plain_text_unchanged() {
    let mut engine = engine();
    let text: Arc<str> = Arc::from("no substitutions, $ alone, $5");
    let formatted = engine.format(text.clone(), &Env::new()).unwrap();
    assert!(Arc::ptr_eq(&text, &formatted));
}

// A whole-formula string keeps its value's type; mixed text produces a string.
#[test]
fn split_fmt_str_shapes() {
    let mut engine = engine();
    let mut env = Env::new();
    env.insert("x", Value::Int(5)).unwrap();
    assert_eq!(split_fmt_str("plain").unwrap(), Value::String("plain".into()));
    assert_eq!(split_fmt_str("a $$ b").unwrap(), Value::String("a $ b".into()));
    let whole = split_fmt_str("${x + 1}").unwrap();
    assert_eq!(engine.resolve_formula(&whole, &env).unwrap(), Value::Int(6));
    let name = split_fmt_str("$x").unwrap();
    assert_eq!(engine.resolve_formula(&name, &env).unwrap(), Value::Int(5));
    let mixed = split_fmt_str("x=$x").unwrap();
    assert_eq!(engine.resolve_formula(&mixed, &env).unwrap(), Value::String("x=5".into()));
}

// Verifies list literals, concatenation, comprehensions, filters, and destructuring.
#[test]
fn list_expressions_and_comprehensions() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert(
        "nums",
        Value::list(vec![Value::Int(1), Value::Int(2), Value::Int(3)].into()),
    );
    let _ = env.insert(
        "pairs",
        Value::list(
            vec![
                Value::list(vec![Value::Int(1), Value::Int(4)].into()),
                Value::list(vec![Value::Int(2), Value::Int(5)].into()),
            ]
            .into(),
        ),
    );
    assert_eq!(
        engine
            .evaluate("[0] + [i + 1 for i in nums if i > 1]", &env)
            .unwrap(),
        Value::list(vec![Value::Int(0), Value::Int(3), Value::Int(4)].into())
    );
    assert_eq!(
        engine
            .evaluate("[key + val for key, val in pairs]", &env)
            .unwrap(),
        Value::list(vec![Value::Int(5), Value::Int(7)].into())
    );
}

// Verifies Python-like list reducers, including their empty-list identities.
#[test]
fn list_reducer_methods() {
    let mut engine = engine();
    let env = Env::new();
    assert_eq!(
        engine.evaluate("[1, 2, 3].sum()", &env).unwrap(),
        Value::Int(6)
    );
    assert_eq!(
        engine.evaluate("[1, 2.5, True].sum()", &env).unwrap(),
        Value::Float(4.5)
    );
    assert_eq!(
        engine.evaluate("[].sum()", &env).unwrap(),
        Value::Int(0)
    );
    assert_eq!(
        engine.evaluate("[1, 'oui', True].all()", &env).unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        engine.evaluate("[0, '', 4].any()", &env).unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        engine.evaluate("[].all()", &env).unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        engine.evaluate("[].any()", &env).unwrap(),
        Value::Bool(false)
    );
}

// Verifies scoped, sequential single and multiple `let` bindings.
#[test]
fn let_expressions_are_scoped_and_sequential() {
    let mut engine = engine();
    let mut env = Env::new();
    let _ = env.insert("x", Value::Int(20));
    assert_eq!(
        engine
            .evaluate("let x = 2, y = x + 3 for x * y", &env)
            .unwrap(),
        Value::Int(10)
    );
    assert_eq!(
        engine
            .evaluate("let x = 2 for let y = x + 1 for [x, y]", &env)
            .unwrap(),
        Value::list(vec![Value::Int(2), Value::Int(3)].into())
    );
    assert_eq!(env.get("x"), Some(&Value::Int(20)));
    assert!(env.get("y").is_none());
}

// Verifies dictionary literals, right-biased merging, and key/value comprehensions.
#[test]
fn dictionary_expressions_and_comprehensions() {
    let mut engine = engine();
    let mut numbers = IndexMap::new();
    numbers.insert(Key("one".into()), Value::Int(1));
    numbers.insert(Key("two".into()), Value::Int(2));
    let mut env = Env::new();
    let _ = env.insert("nums", Value::dict(numbers.into()));

    let mut expected_merge = IndexMap::new();
    expected_merge.insert(Key("a".into()), Value::Int(3));
    expected_merge.insert(Key("b".into()), Value::Int(2));
    assert_eq!(
        engine
            .evaluate("{'a': 1} + {'b': 2, 'a': 3}", &env)
            .unwrap(),
        Value::dict(expected_merge.into())
    );

    assert_eq!(
        engine
            .evaluate("{key: val + 1 for key, val in nums if val > 1}", &env)
            .unwrap(),
        Value::dict(IndexMap::from([(Key("two".into()), Value::Int(3),)]).into())
    );
}

// Verifies that dictionary braces and quoted braces do not terminate inline formulas early.
#[test]
fn dictionary_formulas_are_delimited_correctly() {
    let mut engine = engine();
    assert_eq!(
        engine
            .format(
                "Result: ${{'brace': '}'}.brace}.".into(),
                &Env::new()
            )
            .unwrap(),
        "Result: }.".into()
    );
    assert_eq!(
        full_formula("${{'a': 1} + {'b': 2}}"),
        Some("{'a': 1} + {'b': 2}".into())
    );
    assert_eq!(full_formula("${1} ${2}"), None);

    assert_eq!(
        engine
            .evaluate(
                r#"{'formule': '${id == 'record' and target == $target}'}"#,
                &Env::new(),
            )
            .unwrap(),
        Value::dict(
            IndexMap::from([(
                Key("formule".into()),
                Value::String("${id == 'record' and target == $target}".into()),
            )])
            .into()
        )
    );
    assert_eq!(
        engine
            .evaluate(r##"{"formule": "${id == "record"}"}"##, &Env::new(),)
            .unwrap(),
        Value::dict(
            IndexMap::from([(
                Key("formule".into()),
                Value::String("${id == \"record\"}".into()),
            )])
            .into()
        )
    );
}

#[test]
fn test_type_conversion() {
    let mut engine = engine();
    let env = Env::new();
    assert_eq!(
        engine.evaluate("type(3.2)", &env),
        Ok(Value::Type(Type::Float)),
    );
    assert_eq!(
        engine.evaluate("int(3.3)", &env),
        Ok(Value::Int(3)),
    );
}

#[test]
fn test_static_methods() {
    let mut engine = engine();
    let env = Env::new();
    assert_eq!(
        engine.evaluate("int.min()", &env),
        Ok(Value::Int(i64::MIN)),
    );
    assert_eq!(
        engine.evaluate("int.max()", &env),
        Ok(Value::Int(i64::MAX)),
    );
    assert_eq!(
        engine.evaluate("float.min()", &env),
        Ok(Value::Float(f64::MIN)),
    );
    assert_eq!(
        engine.evaluate("float.max()", &env),
        Ok(Value::Float(f64::MAX)),
    );
}

#[test]
fn test_dict_key_of_various_type() {
    let mut engine = engine();
    let env = Env::new();
    assert_eq!(
        engine.evaluate("let d = {45: 'a'} for d[45]", &env),
        Ok(Value::String("a".into()))
    )
}
/// Above the exact limit, dice are sampled in constant time from the normal approximation.
#[test]
fn many_dice_are_approximated_in_constant_time() {
    let mut engine = engine();
    let env = Env::new();
    // Up to the limit every die is rolled: one-sided dice give an exact total.
    assert_eq!(engine.evaluate("dice(100, 1)", &env).unwrap(), Value::Int(100));
    assert_eq!(engine.evaluate("dice(101, 1)", &env).unwrap(), Value::Int(101));
    // A trillion dice would take hours one by one.
    let started = std::time::Instant::now();
    let Value::Int(total) = engine.evaluate("dice(1000000000000, 6)", &env).unwrap() else {
        panic!("dice must return an integer");
    };
    assert!(started.elapsed() < std::time::Duration::from_secs(1));
    assert!((1_000_000_000_000..=6_000_000_000_000).contains(&total));
    // Sums whose possible values exceed i64 report an overflow instead of wrapping.
    let error = engine.evaluate("dice(4000000000000000000, 6)", &env).unwrap_err();
    assert!(matches!(error.without_context(), Error::Arithmetic(ArithmeticError::Overflow(_))), "{error:#}");
}

/// The approximation keeps the mean and spread of the exact distribution.
#[test]
fn approximated_dice_follow_the_exact_mean_and_spread() {
    let mut engine = engine();
    let env = Env::new();
    let rolls: Vec<f64> = (0..4000)
        .map(|_| engine.evaluate("dice(1000, 6)", &env).unwrap().to_f64().unwrap())
        .collect();
    let mean = rolls.iter().sum::<f64>() / rolls.len() as f64;
    let variance = rolls.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / rolls.len() as f64;
    // Exact: mean 3500, standard deviation sqrt(1000 * 35 / 12) ≈ 54.0.
    assert!((mean - 3500.0).abs() < 5.0, "mean {mean}");
    assert!((variance.sqrt() - 54.0).abs() < 4.0, "deviation {}", variance.sqrt());
    // The same seed gives the same roll.
    let first = Engine::new(Some(7)).evaluate("dice(500, 20)", &env).unwrap();
    assert_eq!(Engine::new(Some(7)).evaluate("dice(500, 20)", &env).unwrap(), first);
}

fn assert_allocation_limit(engine: &mut Engine, source: &str) {
    let started = std::time::Instant::now();
    let error = engine.evaluate(source, &Env::new()).unwrap_err();
    assert!(
        matches!(error.without_context(), Error::Limit(LimitError::Memory { .. })),
        "{source}: {error:#}"
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(2), "{source} was slow");
}

/// Every operation that can build a value larger than its inputs stops at the budget
/// with an error instead of exhausting memory.
#[test]
fn oversized_values_fail_with_an_allocation_error() {
    // A small budget keeps each case fast; the default budget behaves the same way.
    let mut engine = Engine::new(Some(1)).with_max_alloc(4 * 1024 * 1024);
    for source in [
        "range(1000000000000)",
        "range(1000000000000, 0, -1)",
        "genlist(1000000000000, fn i -> i)",
        "list.gen(1000000000000, fn i -> i)",
        "'ab' * 1000000000000",
        "1000000000000 * 'ab'",
        "range(10000).windows(5000)",
        "flatten(genlist(1000, fn _i -> range(10000)))",
        "let big = range(10000) for genlist(10000, fn _i -> big).flat()",
        "let big = range(10000) for str(genlist(10000, fn _i -> big))",
        "let big = range(10000) for genlist(10000, fn _i -> big).join(', ')",
        "let big = range(10000) for error(genlist(10000, fn _i -> big))",
        "let big = range(10000) for [genlist(10000, fn _i -> big)].fmt()",
        "let big = range(10000) for '${l}'.fmt({'l': genlist(10000, fn _i -> big)})",
        "[[x for x in range(1000)] for y in range(1000)]",
        "{x: x for x in range(1000000)}",
        "reduce(range(100000), fn acc, x -> acc + [x], [])",
        "let s = 'a' * 100000 for s.replace('a', 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')",
        "'x'.zfill(1000000000000)",
        "{'k': range(1000000)}",
        "[range(1000000)]",
    ] {
        assert_allocation_limit(&mut engine, source);
    }
}

/// The budget covers one whole evaluation, and the next evaluation starts afresh.
#[test]
fn allocation_budget_is_per_evaluation() {
    let element = size_of::<Value>();
    let mut engine = Engine::new(Some(1)).with_max_alloc(1500 * element);
    let env = Env::new();
    assert_eq!(engine.get_max_alloc(), Some(1500 * element));
    for _ in 0..3 {
        assert_eq!(engine.evaluate("len(range(1000))", &env).unwrap(), Value::Int(1000));
    }
    // Several lists that each fit still share one budget.
    assert_allocation_limit(&mut engine, "len(range(1000)) + len(range(1000))");
    // Ordinary formulas are unaffected by the default budget.
    let mut engine = engine_with_default_budget();
    assert_eq!(
        engine.evaluate("sum([x * 2 for x in range(10000)])", &env).unwrap(),
        Value::Int(99_990_000)
    );
    assert_eq!(engine.evaluate("'7'.zfill(3)", &env).unwrap(), Value::String("007".into()));
    assert_eq!(engine.evaluate("'7'.zfill(3, '*')", &env).unwrap(), Value::String("**7".into()));
    assert_eq!(engine.evaluate("'1234'.zfill(2)", &env).unwrap(), Value::String("1234".into()));
    assert_eq!(
        engine.evaluate("'abc'.replace('', '-')", &env).unwrap(),
        Value::String("-a-b-c-".into())
    );
    assert_eq!(engine.evaluate("range(10, 0, -3)", &env).unwrap().to_string(), "[10, 7, 4, 1]");
    assert_eq!(engine.evaluate("range(0, 10, 3)", &env).unwrap().to_string(), "[0, 3, 6, 9]");
}

/// An engine with the recommended memory limit. The limit is off by default.
fn engine_with_default_budget() -> Engine {
    let engine = Engine::new(Some(1));
    assert_eq!(engine.get_max_alloc(), None, "the memory limit is off by default");
    engine.with_max_alloc(Engine::DEFAULT_MAX_ALLOC)
}
/// Error messages show a short preview of a huge value without rendering all of it.
#[test]
fn diagnostics_of_huge_values_are_bounded() {
    let mut engine = engine();
    let started = std::time::Instant::now();
    let error = engine
        .evaluate("let big = range(10000) for genlist(10000, fn _i -> big) - 1", &Env::new())
        .unwrap_err();
    assert!(started.elapsed() < std::time::Duration::from_secs(2));
    assert!(matches!(error.without_context(), Error::Type(_)), "{error:#}");
    let message = format!("{error:#}");
    assert!(message.contains("[[0, 1, 2,") && message.contains('…'), "{message}");
    assert!(message.len() < 2000, "{} bytes", message.len());
    // Small values keep their complete representation.
    assert_eq!(Value::list(vec![Value::from("a"), Value::Int(1)].into()).diagnostic(), "['a', 1] (type list)");
}

/// The step limit stops formulas that run for a long time in little memory.
#[test]
fn step_limit_stops_long_running_formulas() {
    let env = Env::new();
    let mut engine = Engine::new(Some(1)).with_max_steps(10_000);
    assert_eq!(engine.get_max_steps(), Some(10_000));
    // A fold over 100 000 elements keeps almost nothing alive but does a lot of work.
    let error = engine
        .evaluate("reduce(range(100000), fn acc, x -> acc + x, 0)", &env)
        .unwrap_err();
    assert!(matches!(error.without_context(), Error::Limit(LimitError::Steps { limit: 10_000 })), "{error:#}");
    // The count resets with each top-level evaluation.
    assert_eq!(engine.evaluate("1 + 2", &env).unwrap(), Value::Int(3));
    assert!(engine.steps() > 0 && engine.steps() < 10);
    // Dice rolled one by one cost one step each...
    let mut engine = Engine::new(Some(1)).with_max_steps(50);
    assert!(matches!(
        engine.evaluate("dice(100, 6)", &env).unwrap_err().without_context(),
        Error::Limit(LimitError::Steps { .. })
    ));
    // ...while the approximation above DICE_EXACT_LIMIT is a single step.
    assert!(engine.evaluate("dice(1000000, 6)", &env).is_ok());
}

/// Both limits can be turned off; the step count is still reported.
#[test]
fn limits_can_be_disabled() {
    let env = Env::new();
    let mut engine = Engine::new(Some(1)).with_max_steps(None).with_max_alloc(None);
    assert_eq!((engine.get_max_steps(), engine.get_max_alloc()), (None, None));
    assert_eq!(
        engine.evaluate("reduce(range(100000), fn acc, x -> acc + x, 0)", &env).unwrap(),
        Value::Int(4_999_950_000)
    );
    assert!(engine.steps() > 100_000);
    // Without a memory limit a cumulative budget no longer applies...
    assert_eq!(engine.evaluate("len(range(10000)) + len(range(10000))", &env).unwrap(), Value::Int(20000));
    // ...but an allocation the system cannot satisfy is still an error, not a crash.
    let error = engine.evaluate("range(1000000000000000000)", &env).unwrap_err();
    assert!(matches!(error.without_context(), Error::Limit(LimitError::AllocationFailed { .. })), "{error:#}");
}

/// The lib tests run without the tracking allocator, so the memory limit is cumulative.
#[test]
fn without_the_tracker_memory_is_cumulative() {
    assert!(!crate::tracking::is_active());
    // Memory is only counted when there is a limit to check it against.
    let mut engine = Engine::new(Some(1)).with_max_alloc(Engine::DEFAULT_MAX_ALLOC);
    engine.evaluate("len(range(1000))", &Env::new()).unwrap();
    assert!(engine.allocated() >= 1000 * size_of::<Value>());
}

#[test]
fn env_rejects_invalid_identifiers() {
    let mut env = Env::new();
    for name in ["1invalid", "invalid-char!", "", "hello world", "if"] {
        let error = env.insert(name, Value::Int(42)).unwrap_err();
        assert_eq!(error.name.as_ref(), name);
        assert!(matches!(Error::from(error), Error::InvalidIdentifier(_)));
    }
}

#[test]
fn time_constructors_count_milliseconds_since_the_epoch() {
    let mut engine = engine();
    let mut eval = |source: &str| engine.evaluate(source, &Env::new()).unwrap();
    assert_eq!(eval("time::date(1970, 1, 1)"), Value::Int(0));
    assert_eq!(eval("time::date(2000, 1, 1)"), Value::Int(946_684_800_000));
    assert_eq!(eval("time::date(1969, 12, 31, 23, 59, 59, 999)"), Value::Int(-1));
    assert_eq!(eval("time::date(2024, 2, 29)"), Value::Int(1_709_164_800_000));
    assert_eq!(eval("time::date(1, 1, 1)"), Value::Int(-62_135_596_800_000));
    assert_eq!(eval("time::time(23, 59, 59, 999)"), Value::Int(86_399_999));
    assert_eq!(eval("time::date(2026, 12, 24) + time::time(18, 30) == time::date(2026, 12, 24, 18, 30)"), Value::Bool(true));
    assert_eq!(
        eval("time::from_parts({'year': 2026, 'month': 12, 'day': 24, 'hour': 18, 'minute': 30})"),
        eval("time::date(2026, 12, 24, 18, 30)"),
    );
    assert_eq!(eval("time::from_parts({})"), Value::Int(0));
    assert_eq!(eval("time::from_parts({'hour': 1})"), Value::Int(3_600_000));
}

#[test]
fn time_constructors_refuse_invalid_parts() {
    for source in [
        "time::date(2023, 2, 29)",
        "time::date(2026, 13, 1)",
        "time::date(2026, 4, 31)",
        "time::time(24)",
        "time::time(12, 60)",
        "time::date(2026, 1, 1, 0, 0, 0, 1000)",
        "time::from_parts({'minutes': 3})",
    ] {
        let error = engine().evaluate(source, &Env::new()).unwrap_err();
        assert!(matches!(error.without_context(), Error::InvalidArgument(_)), "{source}: {error:#}");
    }
    let error = engine().evaluate("time::date(400000000, 1, 1)", &Env::new()).unwrap_err();
    assert!(matches!(error.without_context(), Error::Arithmetic(ArithmeticError::Overflow(_))), "{error:#}");
    let error = engine().evaluate("time::date(2026, 1)", &Env::new()).unwrap_err();
    assert!(matches!(error.without_context(), Error::Arity { .. }), "{error:#}");
}

#[test]
fn time_reads_the_parts_of_instants() {
    let mut engine = engine();
    let mut eval = |source: &str| engine.evaluate(source, &Env::new()).unwrap();
    // Expected values from Python's `datetime`.
    let cases: [(i64, [i64; 9]); 4] = [
        (1_798_137_005_250, [2026, 12, 24, 18, 30, 5, 250, 4, 358]),
        (-1, [1969, 12, 31, 23, 59, 59, 999, 3, 365]),
        (-62_135_596_800_000, [1, 1, 1, 0, 0, 0, 0, 1, 1]),
        (1_709_186_828_009, [2024, 2, 29, 6, 7, 8, 9, 4, 60]),
    ];
    let names = ["year", "month", "day", "hour", "minute", "second", "millisecond", "weekday", "yearday"];
    for (instant, expected) in cases {
        for (name, part) in names.iter().zip(expected) {
            assert_eq!(eval(&format!("time::{name}({instant})")), Value::Int(part), "time::{name}({instant})");
        }
        assert_eq!(eval(&format!("time::from_parts(time::to_parts({instant}))")), Value::Int(instant));
        assert_eq!(eval(&format!("time::date_of({instant}) + time::time_of({instant})")), Value::Int(instant));
    }
    assert_eq!(eval("time::time_of(-1)"), Value::Int(86_399_999));
    assert_eq!(eval("time::date_of(-1)"), Value::Int(-86_400_000));
}

#[test]
fn time_builds_and_measures_durations() {
    let mut engine = engine();
    let mut eval = |source: &str| engine.evaluate(source, &Env::new()).unwrap();
    assert_eq!(eval("time::duration(1)"), Value::Int(86_400_000));
    assert_eq!(eval("time::duration(0, 36) == time::duration(1, 12)"), Value::Bool(true));
    assert_eq!(eval("time::duration(1, 2, 3, 4, 5)"), Value::Int(93_784_005));
    assert_eq!(eval("time::duration(0, -1, 30)"), Value::Int(-1_800_000));
    assert_eq!(eval("time::weeks(time::duration(15))"), Value::Int(2));
    assert_eq!(eval("time::days(time::duration(1, 23))"), Value::Int(1));
    assert_eq!(eval("time::hours(time::duration(0, 0, 150))"), Value::Int(2));
    assert_eq!(eval("time::minutes(time::duration(0, 0, 0, 59))"), Value::Int(0));
    assert_eq!(eval("time::seconds(1999)"), Value::Int(1));
    // Rounded toward zero.
    assert_eq!(eval("time::hours(time::duration(0, 0, -90))"), Value::Int(-1));
    assert_eq!(eval("time::date(2026, 12, 25) - time::date(2026, 12, 24) == time::duration(1)"), Value::Bool(true));
    let error = engine.evaluate("time::duration(200000000000)", &Env::new()).unwrap_err();
    assert!(matches!(error.without_context(), Error::Arithmetic(ArithmeticError::Overflow(_))), "{error:#}");
}

#[test]
fn time_moves_by_calendar_months_and_years() {
    let mut engine = engine();
    let mut eval = |source: &str| engine.evaluate(source, &Env::new()).unwrap();
    let same = |eval: &mut dyn FnMut(&str) -> Value, left: &str, right: &str| {
        assert_eq!(eval(left), eval(right), "{left} == {right}");
    };
    same(&mut eval, "time::add_months(time::date(2026, 1, 31, 8), 1)", "time::date(2026, 2, 28, 8)");
    same(&mut eval, "time::add_months(time::date(2024, 1, 31), 1)", "time::date(2024, 2, 29)");
    same(&mut eval, "time::add_months(time::date(2026, 12, 24), 2)", "time::date(2027, 2, 24)");
    same(&mut eval, "time::add_months(time::date(2026, 1, 15), -13)", "time::date(2024, 12, 15)");
    same(&mut eval, "time::add_years(time::date(2024, 2, 29), 1)", "time::date(2025, 2, 28)");
    same(&mut eval, "time::add_years(time::date(2024, 2, 29), 4)", "time::date(2028, 2, 29)");
    assert_eq!(eval("time::days_in_month(2024, 2)"), Value::Int(29));
    assert_eq!(eval("time::days_in_month(2100, 2)"), Value::Int(28));
    assert_eq!(eval("time::days_in_month(2026, 4)"), Value::Int(30));
    assert_eq!(eval("[time::is_leap_year(y) for y in [1900, 2000, 2024, 2026]]"), eval("[false, true, true, false]"));
    let error = engine.evaluate("time::days_in_month(2026, 0)", &Env::new()).unwrap_err();
    assert!(matches!(error.without_context(), Error::InvalidArgument(_)), "{error:#}");
}

#[test]
fn time_parses_instants() {
    let mut engine = engine();
    for (input, format, expected) in [
        ("1970-01-01", "%Y-%m-%d", 0),
        ("1970-01-01T00:00:00Z", "%Y-%m-%dT%H:%M:%SZ", 0),
        ("1970-01-01 00:00:00.1", "%Y-%m-%d %H:%M:%S.%L", 100),
        ("1970-01-01T00:00:00.123456Z", "%Y-%m-%dT%H:%M:%S.%LZ", 123),
        ("1969-12-31T23:59:59.999Z", "%Y-%m-%dT%H:%M:%S.%LZ", -1),
        ("1970-01-01T01:30:00+01:30", "%Y-%m-%dT%H:%M:%S%:z", 0),
        ("1969-12-31T22:30:00-01:30", "%Y-%m-%dT%H:%M:%S%:z", 0),
        ("2024-02-29", "%Y-%m-%d", 1_709_164_800_000),
    ] {
        let source = format!("time::parse('{input}', '{format}')");
        assert_eq!(engine.evaluate(&source, &Env::new()).unwrap(), Value::Int(expected), "{input}");
    }
    for input in ["", "é", "1970-1-01", "2023-02-29", "2024-13-01",
        "1970-01-01T24:00:00", "1970-01-01T00:00:60Z",
        "1970-01-01T00:00:00.Z", "1970-01-01T00:00:00+24:00",
        "1970-01-01T00:00:00Zextra"] {
        let source = format!("time::parse('{input}')");
        let error = engine.evaluate(&source, &Env::new()).unwrap_err();
        assert!(matches!(error.without_context(), Error::InvalidArgument(_)), "{input}: {error:#}");
    }
    let error = engine.evaluate("time::parse('9223372036854775807-01-01')", &Env::new()).unwrap_err();
    assert!(matches!(error.without_context(), Error::Arithmetic(_)), "{error:#}");
}

#[test]
fn time_formats_instants() {
    let mut engine = engine();
    let mut eval = |source: &str| engine.evaluate(source, &Env::new()).unwrap();
    let all = "%Y|%y|%m|%d|%H|%I|%p|%M|%S|%L|%j|%u|%a|%A|%b|%B|%F|%T|%%";
    // Expected values from Python's `strftime`, with `%L` added.
    for (instant, expected) in [
        (1_798_137_005_250i64, "2026|26|12|24|18|06|PM|30|05|250|358|4|Thu|Thursday|Dec|December|2026-12-24|18:30:05|%"),
        (-1, "1969|69|12|31|23|11|PM|59|59|999|365|3|Wed|Wednesday|Dec|December|1969-12-31|23:59:59|%"),
        (-62_135_596_800_000, "0001|01|01|01|00|12|AM|00|00|000|001|1|Mon|Monday|Jan|January|0001-01-01|00:00:00|%"),
    ] {
        assert_eq!(eval(&format!("time::fmt({instant}, '{all}')")), Value::String(expected.into()));
    }
    assert_eq!(eval("time::fmt(0, 'on %A, %d %B %Y at %H:%M')"), Value::String("on Thursday, 01 January 1970 at 00:00".into()));
    for source in ["time::fmt(0, '%Q')", "time::fmt(0, 'ends with %')"] {
        let error = engine.evaluate(source, &Env::new()).unwrap_err();
        assert!(matches!(error.without_context(), Error::InvalidArgument(_)), "{source}: {error:#}");
    }
}

#[test]
fn paths_read_namespaces_and_the_root() {
    let mut engine = engine();
    engine.add_global(&["geo", "units"], "meter", Value::Int(1)).unwrap();
    engine.add_global(&["geo"], "origin", Value::Int(1)).unwrap();
    let mut eval = |source: &str| engine.evaluate(source, &Env::new()).unwrap();
    assert_eq!(eval("geo::units::meter + geo::origin"), Value::Int(2));
    assert_eq!(eval("::geo::origin"), Value::Int(1));
    assert_eq!(eval("::time::year(0)"), Value::Int(1970));
    assert_eq!(eval("::max(1, 2)"), Value::Int(2));
    assert_eq!(eval("::int"), Value::Type(Type::Int));
    // Only local bindings shadow a namespace; `::` reaches it past them.
    assert_eq!(eval("let max = fn a, b -> 0 for ::max(1, 2)"), Value::Int(2));
    assert_eq!(eval("let geo = 5 for ::geo::origin + geo"), Value::Int(6));
    let error = engine.evaluate("let geo = 5 for geo::origin", &Env::new()).unwrap_err();
    assert!(matches!(error.without_context(), Error::Lookup(LookupError::ShadowedNamespace { .. })), "{error:#}");
    assert!(format!("{error:#}").contains("::geo::origin"), "{error:#}");
    for source in ["geo::missing", "missing::origin", "::missing", "geo::units"] {
        let error = engine.evaluate(source, &Env::new()).unwrap_err();
        assert!(matches!(error.without_context(), Error::Lookup(LookupError::UnknownPath { .. })), "{source}: {error:#}");
    }
    let error = engine.evaluate("geo::1", &Env::new()).unwrap_err();
    assert!(matches!(error.without_context(), Error::Syntax { kind: SyntaxError::ExpectedPathSegment { .. }, .. }), "{error:#}");
}

#[test]
fn double_colons_inside_brackets_separate_slice_bounds() {
    let mut engine = engine();
    engine.add_global(&["geo"], "origin", Value::Int(1)).unwrap();
    let mut env = Env::new();
    env.insert("n", Value::Int(2)).unwrap();
    let mut eval = |source: &str| engine.evaluate(source, &env).unwrap();
    let list = |values: &[i64]| Value::list(values.iter().copied().map(Value::Int).collect::<Vec<_>>().into());
    assert_eq!(eval("[1, 2, 3, 4][::2]"), list(&[1, 3]));
    assert_eq!(eval("[1, 2, 3, 4][1::2]"), list(&[2, 4]));
    assert_eq!(eval("[1, 2, 3, 4][::-1]"), list(&[4, 3, 2, 1]));
    assert_eq!(eval("[1, 2, 3, 4][n::n]"), list(&[3]));
    assert_eq!(eval("[10, 20][(geo::origin)]"), Value::Int(20));
    assert_eq!(eval("[10, 20, 30][::(::geo::origin)]"), list(&[10, 20, 30]));
    assert_eq!(eval("[10, 20, 30][[geo::origin][0]]"), Value::Int(20));
    assert_eq!(eval("[10, 20, 30][abs(geo::origin)]"), Value::Int(20));
    // A path in a slice bound displays in parentheses, so the text parses back the same.
    for source in ["xs[(geo::origin)]", "xs[(geo::origin):]", "xs[::(::geo::origin)]"] {
        let expression = compile_expr(source).unwrap();
        assert_eq!(compile_expr(&expression.to_string()).unwrap(), expression, "{source} -> {expression}");
    }
}

#[test]
fn namespaced_builtins_serialize_under_their_path() {
    let mut engine = engine();
    let date = engine.evaluate("time::date", &Env::new()).unwrap();
    assert_eq!(date.to_string(), "<builtin time::date>");
    let json = serde_json::to_string(&date).unwrap();
    assert!(json.contains(r#""namespace":["time"]"#), "{json}");
    let mut env = Env::new();
    env.insert("f", serde_json::from_str(&json).unwrap()).unwrap();
    assert_eq!(engine.evaluate("f(1970, 1, 2)", &env).unwrap(), Value::Int(86_400_000));
    // A host built-in takes the namespace it is registered in.
    let (_, triple) = Value::func("triple", |arguments, _, _| Ok(Value::Int(arguments[0].to_i64()? * 3)));
    engine.add_global(&["host"], "triple", triple).unwrap();
    let triple = engine.evaluate("host::triple", &Env::new()).unwrap();
    let json = serde_json::to_string(&triple).unwrap();
    let mut env = Env::new();
    env.insert("g", serde_json::from_str(&json).unwrap()).unwrap();
    assert_eq!(engine.evaluate("g(2)", &env).unwrap(), Value::Int(6));
    let error = Engine::new(None).evaluate("g(2)", &env).unwrap_err();
    assert!(matches!(error.without_context(), Error::Registry(RegistryError::MissingBuiltin { .. })), "{error:#}");
    assert!(format!("{error:#}").contains("host::triple"), "{error:#}");
    let error = engine.add_global(&["bad name"], "x", Value::Null).unwrap_err();
    assert!(matches!(error, RegistryError::ReservedName(_)));
}

/// Builds an environment from `(name, int)` pairs, in `namespace` when given.
fn namespaced_env(namespace: Option<&[&str]>, values: &[(&str, i64)]) -> Env<'static> {
    let values = values.iter().map(|(name, value)| (Arc::from(*name), Value::Int(*value))).collect::<IndexMap<_, _>>();
    let env = Env::from_index_map(&values).unwrap();
    match namespace {
        Some(namespace) => env.with_namespace(namespace).unwrap(),
        None => env,
    }
}

#[test]
fn environments_in_a_namespace_answer_only_their_paths() {
    let mut engine = engine();
    engine.add_global(&["geo"], "origin", Value::Int(100)).unwrap();
    engine.add_global(&["geo"], "meter", Value::Int(10)).unwrap();
    let free = namespaced_env(None, &[("x", 2)]);
    let geo = namespaced_env(Some(&["geo"]), &[("origin", 1), ("x", 5)]);
    let root = namespaced_env(Some(&[]), &[("x", 3), ("r", 4), ("max", 7), ("geo", 0)]);
    let env = Env::new().with_parent(&free).with_parent(&geo).with_parent(&root);
    let mut eval = |source: &str| engine.evaluate(source, &env);
    for (source, expected) in [
        ("geo::origin", 1),
        ("geo::x", 5),
        // The engine's `geo` answers what the environment's lacks.
        ("geo::meter", 10),
        ("x", 2),
        ("::x", 3),
        ("r + ::r", 8),
        // The root namespace of the environment comes before the engine globals.
        ("max", 7),
        ("::max", 7),
        // A root-namespace binding does not shadow a namespace.
        ("geo + geo::origin", 1),
    ] {
        assert_eq!(eval(source).unwrap(), Value::Int(expected), "{source}");
    }
    let error = eval("origin").unwrap_err();
    assert!(matches!(error.without_context(), Error::Lookup(LookupError::UnknownVariable { .. })), "{error:#}");
    let error = eval("let geo = 1 for geo::origin").unwrap_err();
    assert!(matches!(error.without_context(), Error::Lookup(LookupError::ShadowedNamespace { .. })), "{error:#}");
    assert_eq!(eval("let geo = 1 for ::geo::origin + geo").unwrap(), Value::Int(2));
    // A free host binding shadows a namespace like a local one.
    let shadowing = namespaced_env(None, &[("geo", 1)]);
    let env = Env::new().with_parent(&shadowing).with_parent(&geo);
    let error = engine.evaluate("geo::origin", &env).unwrap_err();
    assert!(matches!(error.without_context(), Error::Lookup(LookupError::ShadowedNamespace { .. })), "{error:#}");
    assert_eq!(engine.evaluate("::geo::origin", &env).unwrap(), Value::Int(1));
    let error = Env::new().with_namespace(&["bad name"]).unwrap_err();
    assert_eq!(error.name.as_ref(), "bad name");
}

#[test]
fn solidified_environments_keep_namespaces_and_lookups() {
    let mut engine = engine();
    let free = namespaced_env(None, &[("x", 1), ("f", 6)]);
    let root = namespaced_env(Some(&[]), &[("x", 2), ("y", 3)]);
    let geo = namespaced_env(Some(&["geo"]), &[("a", 4)]);
    let geo_more = namespaced_env(Some(&["geo"]), &[("a", 40), ("b", 5)]);
    let empty = Env::new();
    let root_top = namespaced_env(Some(&[]), &[("z", 9)]);
    let chains = [
        Env::new().with_parent(&free).with_parent(&root).with_parent(&geo).with_parent(&geo_more),
        // A root binding before a free one of the same name keeps hiding it.
        Env::new().with_parent(&root).with_parent(&free).with_parent(&geo_more).with_parent(&geo),
        empty.clone().with_parent(&geo).with_parent(&free).with_parent(&root),
        // Solidifying a root-namespace environment with free bindings behind it.
        root_top.clone().with_parent(&free).with_parent(&root).with_parent(&geo),
        geo.clone().with_parent(&root).with_parent(&free),
    ];
    let sources = ["x", "::x", "y", "::y", "geo::a", "geo::b", "f", "z", "::z"];
    for chain in &chains {
        let solidified = chain.solidified();
        for source in sources {
            let expected = engine.evaluate(source, chain).map_err(|error| error.without_context().clone());
            let found = engine.evaluate(source, &solidified).map_err(|error| error.without_context().clone());
            match (&expected, &found) {
                (Ok(expected), Ok(found)) => assert_eq!(expected, found, "{source} in {chain:?}"),
                (Err(_), Err(_)) => {}
                _ => panic!("{source}: {expected:?} before solidifying, {found:?} after"),
            }
        }
    }
    assert_eq!(chains[1].solidified().namespace(), None);
    assert_eq!(geo.clone().with_parent(&geo_more).solidified().namespace().unwrap().len(), 1);
    // Expanding with another namespace keeps both.
    let expanded = free.clone().expand(geo.clone());
    assert_eq!(engine.evaluate("x + geo::a", &expanded).unwrap(), Value::Int(5));
}

#[test]
fn engine_globals_take_the_namespaces_they_are_given() {
    let (_, triple) = Value::func("triple", |arguments, _, _| Ok(Value::Int(arguments[0].to_i64()? * 3)));
    let mut geo = Env::new();
    geo.insert("triple", triple).unwrap();
    let geo = geo.with_namespace(&["geo"]).unwrap();
    let free = namespaced_env(None, &[("k", 2)]);
    let globals = Env::new().with_parent(&free).with_parent(&geo).with_parent(&GLOBAL_ENV).solidified();
    let mut engine = Engine::new(None).with_globals(globals);
    assert_eq!(engine.evaluate("geo::triple(k) + ::k + time::year(0)", &Env::new()).unwrap(), Value::Int(1978));
    let triple = engine.evaluate("geo::triple", &Env::new()).unwrap();
    assert!(serde_json::to_string(&triple).unwrap().contains(r#""namespace":["geo"]"#));
    // A closure captures root-namespace host bindings, and leaves the engine globals dynamic.
    let root = namespaced_env(Some(&[]), &[("r", 4)]);
    let closure = engine.evaluate("fn -> r + k", &root).unwrap();
    assert_eq!(closure.call(&[], &mut engine, &Env::new()).unwrap(), Value::Int(6));
}

#[test]
fn characters_have_literals_and_convert_to_and_from_integers() {
    let mut engine = engine();
    let env = Env::new();
    for (source, expected) in [
        ("c'a'", Value::Char('a')),
        ("c\"'\"", Value::Char('\'')),
        ("c'\\n'", Value::Char('\n')),
        ("c'\\u00e9'", Value::Char('é')),
        ("char(97)", Value::Char('a')),
        ("char('z')", Value::Char('z')),
        ("char(c'z')", Value::Char('z')),
        ("int(c'a')", Value::Int(97)),
        ("str(c'a')", Value::String("a".into())),
        ("len(c'a')", Value::Int(1)),
        ("bool(c' ')", Value::Bool(true)),
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), expected, "{source}");
    }
    for source in ["char(-1)", "char(55296)", "char(1114112)", "char('')", "char('ab')"] {
        let error = engine.evaluate(source, &env).unwrap_err();
        assert!(matches!(error.without_context(), Error::Conversion(ConversionError::InvalidChar { .. })), "{source}: {error:#}");
    }
    // `c` stays a name when no quote follows it.
    let mut named = Env::new();
    let _ = named.insert("c", Value::Int(2));
    assert_eq!(engine.evaluate("c + c", &named).unwrap(), Value::Int(4));
    assert_eq!(Value::Char('\'').repr().as_ref(), "c'\\''");
    assert_eq!(engine.evaluate(&Value::Char('\'').repr(), &env).unwrap(), Value::Char('\''));
    assert_eq!(Value::Char('a').display(), "a");
    assert_eq!(engine.format("${c'x'}!".into(), &env).unwrap().as_ref(), "x!");
}

#[test]
fn strings_index_and_iterate_as_characters() {
    let mut engine = engine();
    let env = Env::new();
    for (source, expected) in [
        ("'abc'[0]", Value::Char('a')),
        ("'abc'[-1]", Value::Char('c')),
        ("'héllo'[1]", Value::Char('é')),
        ("'héllo'.1", Value::Char('é')),
        ("[x for x in 'ab']", Value::list(vec![Value::Char('a'), Value::Char('b')].into())),
        ("list('ab')", Value::list(vec![Value::Char('a'), Value::Char('b')].into())),
        ("'abc'[1:]", Value::String("bc".into())),
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), expected, "{source}");
    }
    // Formulas written for one-character strings keep working.
    for source in [
        "'abc'[0] == 'a'",
        "'abc'[0].upper() == 'A'",
        "'abc'[0] + 'bc' == 'abc'",
        "[x for x in 'ab'] == ['a', 'b']",
        "'abc'[0] in 'cat'",
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), Value::Bool(true), "{source}");
    }
}

#[test]
fn characters_compare_and_concatenate_with_strings() {
    let mut engine = engine();
    let env = Env::new();
    for source in [
        "c'a' == 'a' and 'a' == c'a'",
        "c'a' != 'ab' and c'a' != c'b'",
        "c'a' < c'b' and c'a' < 'ab' and 'b' > c'a'",
        "c'a' + c'b' == 'ab'",
        "c'a' + 'bc' == 'abc' and 'ab' + c'c' == 'abc'",
        "c'-' * 3 == '---' and 2 * c'x' == 'xx'",
        "'a-b'.replace(c'-', c'+') == 'a+b'",
        "'a,b'.split(c',') == ['a', 'b']",
        "'abc'.indexof(c'c') == 2 and indexof('abc', c'b') == 1",
        "'abc'.startswith(c'a') and 'abc'.endswith(c'c')",
        "['a', 'b'].join(c'/') == 'a/b'",
        "c'ß'.upper() == 'SS' and c'É'.lower() == 'é'",
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), Value::Bool(true), "{source}");
    }
    assert_eq!(
        engine.evaluate("['b', c'a', c'c', 'ab'].sort()", &env).unwrap(),
        Value::list(vec![Value::Char('a'), "ab".into(), "b".into(), Value::Char('c')].into())
    );
    // Keys keep types apart, as `1` and `1.0` do.
    assert!(!Value::Char('a').strict_eq(&"a".into()));
    assert!(engine.evaluate("{'a': 1}[c'a']", &env).is_err());
    assert_eq!(engine.evaluate("{c'a': 1}[c'a']", &env).unwrap(), Value::Int(1));
    assert!(engine.evaluate("c'a' + 1", &env).is_err());
}

#[test]
fn characters_and_strings_share_character_tests() {
    let mut engine = engine();
    let env = Env::new();
    for (source, expected) in [
        ("c'a'.isalpha()", true), ("c'1'.isalpha()", false),
        ("c'7'.isdigit()", true), ("c'½'.isdigit()", false),
        ("c'½'.isnumeric()", true), ("c'a'.isalnum()", true),
        ("c'_'.isword()", true), ("c'-'.isword()", false),
        ("c'\\t'.isspace()", true), ("c'A'.isupper()", true),
        ("c'a'.islower()", true), ("c'é'.isascii()", false),
        ("c'!'.ispunct()", true), ("c'a'.ispunct()", false),
        ("'abc'.isalpha()", true), ("'ab1'.isalpha()", false),
        ("''.isalpha()", false), ("''.isspace()", false),
        ("'123'.isdigit()", true), ("'snake_case'.isword()", true),
        ("'HI'.isupper()", true), ("'Hi'.isupper()", false),
        ("' \\n'.isspace()", true), ("'été'.isascii()", false),
    ] {
        assert_eq!(engine.evaluate(source, &env).unwrap(), Value::Bool(expected), "{source}");
    }
}

#[test]
fn characters_serialize_apart_from_strings() {
    for value in [Value::Char('a'), Value::Char('\''), Value::Char('🎲')] {
        let json = serde_json::to_string(&value).unwrap();
        let restored: Value = serde_json::from_str(&json).unwrap();
        assert!(restored.strict_eq(&value), "{json}");
    }
    let text: Value = serde_json::from_str(&serde_json::to_string(&Value::String("a".into())).unwrap()).unwrap();
    assert!(!text.strict_eq(&Value::Char('a')));
    let ast = Expr::Literal(Value::Char('x'));
    let saved = serde_json::to_string(&ExprSerializer::try_from(&ast).unwrap()).unwrap();
    assert_eq!(Expr::try_from(serde_json::from_str::<ExprSerializer>(&saved).unwrap()).unwrap(), ast);
}
