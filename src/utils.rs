use crate::err::{ArithmeticError, IdentifierError, LookupError};
use indexmap::IndexMap;
use rand::{Rng, RngExt};
use std::cmp::Ordering;
use std::sync::Arc;

use crate::{engine::Engine, err::{ArgumentCount, Error, Result, ResultContext, bail, error}, expr::Expr, func::{Closure, UserFunction, Function}, parser::{BinaryOperator, Parser, Tokenizer, compile_expr, is_reserved_binding}, values::{Key, List, Type, Value}};

/// Returns whether `s` is a valid variable name: non-empty, made of letters, digits and
/// `_`, starting with a non-digit, and outside the reserved words
/// (see [`is_reserved_binding`](crate::is_reserved_binding)).
pub fn is_identifier(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if s.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        return false;
    }
    for c in s.chars() {
        if !is_word(c) {
            return false;
        }
    }
    !is_reserved_binding(s)
}

/// Estimates the length of `value`'s text form (`Display`, `repr` or `display`),
/// returning `limit` as soon as the estimate reaches it.
///
/// Lists and dictionaries share their contents, so the text of a small value can be far
/// larger than its memory. Walking with an explicit stack and an early exit keeps this
/// check bounded by `limit` and safe for deeply nested values.
pub(crate) fn text_size_bound(value: &Value, limit: usize) -> usize {
    // A stack of iterators keeps the walk's own memory proportional to nesting depth.
    let mut total = 0_usize;
    let mut stack: Vec<Box<dyn Iterator<Item = &Value> + '_>> =
        vec![Box::new(std::iter::once(value))];
    while let Some(items) = stack.last_mut() {
        let Some(value) = items.next() else {
            stack.pop();
            continue;
        };
        let own = match value {
            Value::String(text) => text.len().saturating_add(2),
            Value::List { list: values, .. } => {
                stack.push(Box::new(values.iter()));
                values.len().saturating_mul(2).saturating_add(2)
            }
            Value::Dict { dict: entries, .. } => {
                stack.push(Box::new(entries.iter().flat_map(|(key, value)| [&key.0, value])));
                entries.len().saturating_mul(4).saturating_add(2)
            }
            Value::Func(_) | Value::Type(_) => 64,
            _ => 24,
        };
        total = total.saturating_add(own);
        if total >= limit {
            return limit;
        }
    }
    total
}

/// Converts an `i64` to an `f64`, failing when the conversion loses precision.
pub(crate) fn try_i64_to_f64(value: i64) -> Result<f64> {
    // Max integer f64 can represent precisely is 2^53 - 1
    const MAX_SAFE_INT: i64 = (1 << 53) - 1;
    const MIN_SAFE_INT: i64 = -MAX_SAFE_INT;

    if (MIN_SAFE_INT..=MAX_SAFE_INT).contains(&value) {
        Ok(value as f64)
    } else {
        Err(Error::Arithmetic(ArithmeticError::Overflow("int unrepresentable as a float".into())))
    }
}

/// A function name for an error message, or an empty name when allocations are
/// forbidden.
pub(crate) fn owned_name(name: &str) -> String {
    if crate::err::alloc_forbidden() {
        String::new()
    } else {
        name.to_owned()
    }
}

pub(crate) fn expect_arity(name: &str, arguments: &[Value], expected: usize) -> Result<()> {
    if arguments.len() != expected {
        return Err(Error::Arity {
            function: owned_name(name), expected: ArgumentCount::Exactly(expected),
            actual: arguments.len(),
        });
    }
    Ok(())
}

/// Checks that a call to `name` received between `min` and `max` arguments, inclusive.
///
/// # Errors
///
/// [`Error::Arity`] with the accepted range when `actual` is outside it.
pub(crate) fn expect_arity_between(name: &str, actual: usize, min: usize, max: usize) -> Result<()> {
    if !(min..=max).contains(&actual) {
        return Err(Error::Arity {
            function: owned_name(name), expected: ArgumentCount::Between { min, max }, actual,
        });
    }
    Ok(())
}

/// Computes `base ** exponent % modulo` by square-and-multiply, in `O(log exponent)` steps
/// and without building the full power. Backs the three-argument form of `pow`.
///
/// # Errors
///
/// [`Error::NumericDomain`] when `modulo` is zero or negative, or `exponent` is negative.
pub(crate) fn pow_mod(base: i64, exponent: i64, modulo: i64) -> Result<i64> {
    if modulo == 0 {
        return Err(Error::Arithmetic(ArithmeticError::NumericDomain("modulo by zero".into())));
    }
    if modulo < 0 {
        return Err(Error::Arithmetic(ArithmeticError::NumericDomain("modulo must be positive".into())));
    }
    if exponent < 0 {
        return Err(Error::Arithmetic(ArithmeticError::NumericDomain("exponent must be nonnegative".into())));
    }
    if modulo == 1 {
        return Ok(0);
    }
    let mut result = 1_i128;
    let mut base: i128 = base.rem_euclid(modulo) as i128;
    let modulo: i128 = modulo as i128;
    let mut exponent = exponent;
    while exponent > 0 {
        if exponent % 2 == 1 {
            result = (result * base) % modulo;
        }
        exponent /= 2;
        base = (base * base) % modulo;
    }
    Ok(result as i64)
}

/// Raises a number to a power, optionally modulo `modulo`. Backs `**` and `pow`.
pub(crate) fn power_values(base: &Value, exponent: &Value, modulo: Option<&Value>) -> Result<Value> {
    let modulo = modulo.map(|m| match m {
        Value::Int(value) => Ok(*value),
        _ => bail!(Type, "modulo must be an integer"),
    }).transpose()?;
    if let (Value::Int(base), Value::Int(exponent)) = (base, exponent) {
        if *exponent >= 0 {
            if let Some(modulo) = modulo {
                return pow_mod(*base, *exponent, modulo).map(Value::Int);
            }
            let exponent = u32::try_from(*exponent)
                .map_err(|_| error!(ArithmeticError::Overflow, "The exponent for pow is too large"))?;
            return base
                .checked_pow(exponent)
                .map(Value::Int)
                .ok_or_else(|| error!(ArithmeticError::Overflow, "Numeric overflow in pow"));
        }
        if modulo.is_some() {
            return Err(Error::InvalidArgument("pow's modulo must be > 0".into()))
        }
    }
    if modulo.is_some() {
        return Err(Error::InvalidArgument("pow mod is not supported for float operands".into()))
    }

    let base = match base {
        Value::Int(value) => try_i64_to_f64(*value)?,
        Value::Float(value) => *value,
        _ => bail!(Type, "pow base must be numeric"),
    };
    let exponent = match exponent {
        Value::Int(value) => try_i64_to_f64(*value)?,
        Value::Float(value) => *value,
        _ => bail!(Type, "pow exponent must be numeric"),
    };
    if base == 0.0 && exponent < 0.0 {
        bail!(ArithmeticError::NumericDomain, "pow cannot raise zero to a negative power")
    }
    if base < 0.0 && exponent.fract() != 0.0 {
        bail!(ArithmeticError::NumericDomain, "pow does not support complex results")
    }
    let result = base.powf(exponent);
    Ok(Value::Float(result))
}

/// Sums numbers. The sum stays an integer until a float appears.
pub(crate) fn sum_values(values: &[Value]) -> Result<Value> {
    let mut integer_total = 0_i64;
    let mut float_total = 0.0_f64;
    let mut has_float = false;
    for value in values {
        match value {
            Value::Int(value) => {
                if has_float {
                    float_total += *value as f64;
                } else {
                    integer_total = integer_total
                        .checked_add(*value)
                        .ok_or_else(|| error!(ArithmeticError::Overflow, "Numeric overflow in sum"))?;
                }
            }
            Value::Bool(value) => {
                let value = if *value { 1_i64 } else { 0_i64 };
                if has_float {
                    float_total += value as f64;
                } else {
                    integer_total = integer_total
                        .checked_add(value)
                        .ok_or_else(|| error!(ArithmeticError::Overflow, "Numeric overflow in sum"))?;
                }
            }
            Value::Float(value) => {
                if !has_float {
                    float_total = integer_total as f64;
                    has_float = true;
                }
                float_total += value;
            }
            value => bail!(Type,
                "sum cannot add {}: every list element must be numeric",
                value.diagnostic()
            ),
        }
    }
    if has_float {
        Ok(Value::Float(float_total))
    } else {
        Ok(Value::Int(integer_total))
    }
}

/// Multiplies numbers. The product stays an integer until a float appears.
pub(crate) fn mul_values(values: &[Value]) -> Result<Value> {
    let mut integer_total = 1_i64;
    let mut float_total = 1.0_f64;
    let mut has_float = false;
    for value in values {
        match value {
            Value::Int(value) => {
                if has_float {
                    float_total *= *value as f64;
                } else {
                    integer_total = integer_total
                        .checked_mul(*value)
                        .ok_or_else(|| error!(ArithmeticError::Overflow, "Numeric overflow in mul"))?;
                }
            }
            Value::Bool(value) => {
                let value = if *value { 1_i64 } else { 0_i64 };
                if has_float {
                    float_total *= value as f64;
                } else {
                    integer_total = integer_total
                        .checked_mul(value)
                        .ok_or_else(|| error!(ArithmeticError::Overflow, "Numeric overflow in mul"))?;
                }
            }
            Value::Float(value) => {
                if !has_float {
                    float_total = integer_total as f64;
                    has_float = true;
                }
                float_total *= value;
            }
            value => bail!(Type,
                "mul cannot multiply {}: every list element must be numeric",
                value.diagnostic()
            ),
        }
    }
    if has_float {
        Ok(Value::Float(float_total))
    } else {
        Ok(Value::Int(integer_total))
    }
}

/// Returns the position of the first occurrence of `needle` in `haystack`, counted in
/// characters, or `null` when it is absent.
pub(crate) fn indexof_str(haystack: &str, needle: &str) -> Value {
    if let Some(index) = haystack.find(needle) {
        let scalar_index = haystack[..index].chars().count();
        Value::Int(scalar_index as i64)
    } else {
        Value::Null
    }
}
/// Returns the key of the first entry (in insertion order) whose value equals `needle` with
/// formula `==`, or `null` when there is none.
pub(crate) fn indexof_object(haystack: &IndexMap<Key, Value>, needle: &Value) -> Value {
    for (key, value) in haystack.iter() {
        if value == needle {
            return key.0.clone();
        }
    }
    Value::Null
}
/// Pairs up the lists element by element: the result's `i`-th row is a list of the `i`-th
/// element of every input. It stops at the shortest input, and an empty input list of lists
/// gives an empty result.
pub(crate) fn zip_arrays(arrays: &[List]) -> Value {
    let mut res = Vec::new();
    let mut its = arrays.iter().map(|array| array.iter()).collect::<Vec<_>>();
    loop {
        let mut row = Vec::new();
        for it in &mut its {
            if let Some(value) = it.next() {
                row.push(value.clone());
            } else {
                return Value::list(res.into());
            }
        }
        res.push(Value::list(row.into()));
    }
}

/// Follows `path` into nested lists and dictionaries: a segment that parses as a
/// non-negative integer indexes a list, any other segment is a dictionary key.
///
/// # Errors
///
/// When a segment is missing, returns `default` if one was given, and otherwise
/// [`Error::IndexOutOfBounds`] or [`Error::UnknownKey`]. A type error when a segment meets a
/// value it cannot index (including a numeric segment on a dictionary).
pub(crate) fn get_path(obj: &Value, path: &[&str], default: Option<Value>) -> Result<Value> {
    if path.is_empty() {
        return Ok(obj.clone());
    }
    match (obj, path[0].parse::<usize>()) {
        (Value::List { list: values, .. }, Ok(index)) => {
            if let Some(value) = values.get(index) {
                get_path(value, &path[1..], default)
            } else {
                default.ok_or_else(|| Error::Lookup(LookupError::IndexOutOfBounds { index: index as i128, length: values.len() }))
            }
        }
        (Value::Dict { dict: values, .. }, Err(_)) => {
            let key = Key(Value::String(path[0].into())); 
            if let Some(value) = values.get(&key) {
                get_path(value, &path[1..], default)
            } else {
                default.ok_or_else(|| Error::Lookup(LookupError::UnknownKey { key: path[0].to_owned().into() }))
            }
        }
        _ => bail!(Type,
            "Cannot access segment `{}` in {}: traversal requires a list indexed by an integer or a dictionary indexed by a string",
            path[0],
            obj.diagnostic()
        ),
    }
}
/// Returns whether [`get_path`] would find a value at `path`. Never fails.
pub(crate) fn has_path(obj: &Value, path: &[&str]) -> bool {
    if path.is_empty() {
        return true;
    }
    match (obj, path[0].parse::<usize>()) {
        (Value::List { list: values, .. }, Ok(index)) => values
            .get(index)
            .is_some_and(|value| has_path(value, &path[1..])),
        (Value::Dict { dict: values, .. }, Err(_)) => values
            .get(&Key(Value::String(path[0].into())))
            .is_some_and(|value| has_path(value, &path[1..])),
        _ => false,
    }
}
/// Shuffles `values` in place with the Fisher-Yates algorithm, so every order is equally
/// likely and the result depends only on the engine's RNG state.
pub(crate) fn shuffle(values: &mut [Value], rng: &mut impl Rng) {
    for i in (1..values.len()).rev() {
        let j = rng.random_range(0..=i);
        values.swap(i, j);
    }
}
/// Returns the smallest (`ord == Less`) or largest (`ord == Greater`) of `values` by
/// formula ordering. On ties the first one wins. A value incomparable with the current best
/// (NaN, or a value of another type) is skipped.
///
/// # Errors
///
/// Fails when `values` is empty.
pub(crate) fn minmax(values: &[Value], ord: Ordering) -> Result<Value> {
    let mut iter = values.iter();
    let first = iter
        .next()
        .ok_or_else(|| error!(InvalidArgument, "min/max requires at least one argument"))?;
    let mut best = first.clone();
    for value in iter {
        if value.partial_cmp(&best) == Some(ord) {
            best = value.clone();
        }
    }
    Ok(best)
}

/// Checks the syntax of a formula without evaluating it.
///
/// The formula may be wrapped in `${...}`, and variables may be written `$name`. Names and
/// types are checked only at evaluation.
///
/// # Errors
///
/// The first lexical or syntax error.
pub fn validate_formula_syntax(expression: &str) -> Result<()> {
    let expression = full_formula(expression).unwrap_or(expression);
    let expression = strip_formula_dollars(expression);
    let tokens = Tokenizer::new(&expression)
        .tokenize()
        .with_context(|| format!("Lexical error in formula '{expression}'"))?;
    Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expression}'"))?;
    Ok(())
}

/// Parses the expression at the start of `source`, as far as the grammar extends it, and
/// returns it with the byte offset just after its last token.
///
/// The text after the expression may be anything, which makes this suited to formulas
/// embedded in a larger text.
///
/// # Errors
///
/// Fails for an empty or invalid expression, including an incomplete one such as `a +` or
/// `a(`.
///
/// # Examples
///
/// ```
/// let (_, end) = formulas::parse_next("a*a+3, b+5")?;
/// assert_eq!(end, 5);
/// # Ok::<(), formulas::Error>(())
/// ```
pub fn parse_next(source: &str) -> Result<(Expr, usize)> {
    let mut parser = Parser::new(Vec::new());
    parser.tokenizer = Some(Tokenizer::new(source));
    let expression = parser
        .parse_expression()
        .map_err(|error| parser.lexical_error.take().unwrap_or(error))?;
    let char_end = parser.token_ends[parser.position - 1];
    let byte_end = source.char_indices().nth(char_end).map(|(i, _)| i).unwrap_or(source.len());
    Ok((expression, byte_end))
}

/// Returns whether `text` contains a substitution: a `${`, or a `$` followed by a name
/// (a letter or `_` first). `$$` is a literal `$`.
pub fn has_formula_substitution(text: &str) -> bool {
    fmt_pieces(text).any(|piece| !matches!(piece, FmtPiece::Text(_) | FmtPiece::Dollar))
}

/// Returns the expression of a text that is entirely one formula: either `${expression}`,
/// with the delimiters at its very start and end, or a bare expression, surrounding
/// whitespace allowed.
///
/// Returns `None` for any other text.
pub fn full_formula(text: &str) -> Option<&str> {
    if !text.starts_with("${") {
        let text = text.trim();
        let (_next_expr, end) = parse_next(text).ok()?;
        if end != text.len() {
            return None;
        }
        return Some(&text[..end]);
    }
    let chars = text.chars().collect::<Vec<_>>();
    let end = find_formula_end(&chars, 2)?;
    if end + 1 != chars.len() || end == 2 {
        return None;
    }
    Some(&text[2..text.len() - 1])
}
/// Returns the expression of a text that is entirely `${expression}`, with the delimiters
/// at its very start and end, or `None`.
pub fn fully_wrapped_formula(text: &str) -> Option<&str> {
    if !text.starts_with("${") {
        return None;
    }
    let chars = text.chars().collect::<Vec<_>>();
    let end = find_formula_end(&chars, 2)?;
    if end + 1 != chars.len() || end == 2 {
        return None;
    }
    Some(&text[2..text.len() - 1])
}

/// Finds the closing quote of a string whose whole content is one `${...}` formula.
///
/// The embedded formula may use the outer quote character for its own strings, as in
/// `'${status == 'ready'}'`. The `${...}` delimiters mark the outer boundary, so the
/// tokenizer keeps the whole formula string.
pub(crate) fn quoted_formula_literal_end(chars: &[char], quote_start: usize) -> Option<usize> {
    let quote = *chars.get(quote_start)?;
    if !matches!(quote, '\'' | '"')
        || chars.get(quote_start + 1) != Some(&'$')
        || chars.get(quote_start + 2) != Some(&'{')
    {
        return None;
    }

    let formula_end = find_formula_end(chars, quote_start + 3)?;
    (chars.get(formula_end + 1) == Some(&quote)).then_some(formula_end + 1)
}

/// Finds the `}` closing an inline formula, skipping dictionary braces and strings.
/// `chars` is the text as characters; `start` and the result are character indexes.
pub(crate) fn find_formula_end(chars: &[char], start: usize) -> Option<usize> {
    scan_formula_end(chars.iter().copied().enumerate().skip(start))
}

/// Like [`find_formula_end`], on a `&str`: `start` and the result are byte offsets.
pub(crate) fn find_formula_end_in(text: &str, start: usize) -> Option<usize> {
    scan_formula_end(text[start..].char_indices().map(|(index, character)| (start + index, character)))
}

/// Returns the position of the first `}` outside strings and nested braces, among
/// `(position, character)` pairs.
fn scan_formula_end(characters: impl Iterator<Item = (usize, char)>) -> Option<usize> {
    let mut brace_depth = 0_usize;
    let mut quote = None;
    let mut escaped = false;
    for (index, character) in characters {
        if let Some(active_quote) = quote {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == active_quote {
                quote = None;
            }
            continue;
        }
        match character {
            '\'' | '"' => quote = Some(character),
            '{' => brace_depth += 1,
            '}' if brace_depth == 0 => return Some(index),
            '}' => brace_depth -= 1,
            _ => {}
        }
    }
    None
}

/// One piece of a format string, borrowed from it. See [`fmt_pieces`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FmtPiece<'a> {
    /// Text without substitutions, copied as is. Includes a lone `$`, and a `$` followed by
    /// a digit.
    Text(&'a str),
    /// `$$`, which stands for one `$`.
    Dollar,
    /// `${expression}`: the text between the delimiters.
    Formula(&'a str),
    /// `$name`: the name, which starts with a letter or `_`.
    Name(&'a str),
    /// The `$` of a `${` without its closing `}`. Scanning resumes after the `$`.
    Unclosed,
}

/// Splits a format string into [`FmtPiece`]s, left to right, without allocating.
///
/// Every consumer of format strings ([`Engine::format`], [`compile_fmt`](crate::compile_fmt),
/// [`split_fmt_str`], [`has_formula_substitution`]) reads them through this scanner, so they
/// agree on where substitutions start and end.
pub(crate) fn fmt_pieces(text: &str) -> impl Iterator<Item = FmtPiece<'_>> {
    let mut position = 0;
    std::iter::from_fn(move || {
        let rest = &text[position..];
        let mut characters = rest.chars();
        let first = characters.next()?;
        if first != '$' {
            let length = rest.find('$').unwrap_or(rest.len());
            position += length;
            return Some(FmtPiece::Text(&rest[..length]));
        }
        let piece = match characters.next() {
            Some('$') => {
                position += 2;
                FmtPiece::Dollar
            }
            Some('{') => match find_formula_end_in(text, position + 2) {
                Some(end) => {
                    let formula = &text[position + 2..end];
                    position = end + 1;
                    FmtPiece::Formula(formula)
                }
                None => {
                    position += 1;
                    FmtPiece::Unclosed
                }
            },
            Some(character) if is_word(character) && !character.is_ascii_digit() => {
                let length = rest[1..].find(|character| !is_word(character)).unwrap_or(rest.len() - 1);
                position += 1 + length;
                FmtPiece::Name(&rest[1..1 + length])
            }
            _ => {
                position += 1;
                FmtPiece::Text(&rest[..1])
            }
        };
        Some(piece)
    })
}

/// Compiles the pieces of a format string into the values `list.fmt` concatenates: the
/// literal text, as strings, and one function with no parameters per substitution.
/// Adjacent literal pieces are merged.
///
/// # Errors
///
/// [`Error::UnclosedFormula`] for a `${` without its `}`, and lexical or syntax errors in
/// the substitutions.
pub(crate) fn fmt_parts(text: &str) -> Result<Vec<Value>> {
    let mut parts = Vec::new();
    let mut literal = String::new();
    for piece in fmt_pieces(text) {
        let expression = match piece {
            FmtPiece::Text(text) => {
                literal.push_str(text);
                continue;
            }
            FmtPiece::Dollar => {
                literal.push('$');
                continue;
            }
            FmtPiece::Unclosed => return Err(Error::UnclosedFormula),
            FmtPiece::Formula(formula) => compile_expr(&strip_formula_dollars(formula))?,
            FmtPiece::Name(name) => name_expression(name)?,
        };
        if !literal.is_empty() {
            parts.push(Value::String(std::mem::take(&mut literal).into()));
        }
        parts.push(Value::Func(Arc::new(Function::User(Closure::without_captures(
            UserFunction::new(None, Arc::new(expression)),
        )))));
    }
    if !literal.is_empty() {
        parts.push(Value::String(literal.into()));
    }
    Ok(parts)
}

/// The expression a `$name` substitution evaluates: the type when `name` is a type name,
/// the joker for `_` (an error when evaluated), and the variable otherwise. Built directly,
fn name_expression(name: &str) -> Result<Expr> {
    match (Type::from_name(name), name) {
        (Some(value_type), _) => Ok(Expr::Literal(Value::Type(value_type))),
        (None, "_") => Ok(Expr::Joker),
        (None, "true") => Ok(Expr::Literal(Value::Bool(true))),
        (None, "false") => Ok(Expr::Literal(Value::Bool(false))),
        (None, "null") => Ok(Expr::Literal(Value::Null)),
        (None, reserved) if is_reserved_binding(reserved) => Err(IdentifierError { name: reserved.into() }.into()),
        (None, name) => Ok(Expr::Variable(name.into())),
    }
}

/// Builds `parts.fmt()`, the expression that concatenates [`fmt_parts`] as text.
pub(crate) fn fmt_call(parts: Vec<Value>) -> Expr {
    Expr::Call(
        Arc::new(Expr::Get(Arc::new(Expr::Literal(Value::list(parts.into()))), "fmt".into())),
        Arc::from([]),
    )
}

/// Turns an iterable value into the rows bound to a comprehension's targets.
pub(crate) fn comprehension_rows(iterable: Value, target_count: usize) -> Result<Vec<List>> {
    match (iterable, target_count) {
        (Value::List { list: values, .. }, 1) => Ok(values.iter().map(|value| List::from([value.clone()])).collect::<Vec<List>>()),
        (Value::List { list: values, .. }, _) => values
            .iter()
            .map(|value| match value {
                Value::List { list: row, .. } => Ok(row.clone()),
                _ => bail!(Type, "List unpacking requires nested lists"),
            })
            .collect(),
        (Value::Dict { dict: values, .. }, 1) => Ok(values
            .keys()
            .map(|key| List::from([key.0.clone()]))
            .collect::<Vec<List>>()),
        (Value::Dict { dict: values, .. }, 2) => Ok(values
            .iter()
            .map(|(key, value)| List::from([key.0.clone(), value.clone()]))
            .collect::<Vec<List>>()),
        (Value::Dict { .. }, expected) => bail!(InvalidArgument,
            "A dictionary can be iterated with one variable (key) or two variables (key, value), not {expected}"
        ),
        (Value::String(value), 1) => Ok(value
            .chars()
            .map(|character| List::from([Value::Char(character)]))
            .collect::<Vec<List>>()),
        (Value::String(_), _) => {
            bail!(InvalidArgument, "A string can only be iterated with one variable")
        }
        (value, _) => bail!(Type,
            "A comprehension cannot iterate over {}: a list, dictionary, or string is required",
            value.diagnostic()
        ),
    }
}

/// Rounds `value` to `digits` decimal places, ties to even, like Python's `round`.
pub(crate) fn python_round(value: f64, digits: i64) -> Result<f64> {
    let digits = i32::try_from(digits).map_err(|_| error!(InvalidArgument, "Number of decimal places out of range"))?;
    let factor = 10_f64.powi(digits);
    
    if !factor.is_finite() || factor == 0.0 {
        bail!(InvalidArgument, "Number of decimal places out of range")
    }
    let scaled = value * factor;
    if !scaled.is_finite() {
        bail!(ArithmeticError::NumericDomain, "Cannot round this value")
    }
    let rounded = scaled.round_ties_even();
    Ok(rounded / factor)
}

/// Strips the `$` sigils of `$name` variables from an expression.
pub(crate) fn strip_formula_dollars(expression: &str) -> String {
    let chars: Vec<char> = expression.chars().collect();
    let mut output = String::new();
    let mut index = 0;
    let mut quote = None;
    let mut escaped = false;
    while index < chars.len() {
        let character = chars[index];
        if let Some(active_quote) = quote {
            output.push(character);
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == active_quote {
                quote = None;
            }
            index += 1;
            continue;
        }
        if matches!(character, '\'' | '"') {
            if let Some(quote_end) = quoted_formula_literal_end(&chars, index) {
                output.extend(chars[index..=quote_end].iter());
                index = quote_end + 1;
                continue;
            }
            quote = Some(character);
            output.push(character);
            index += 1;
            continue;
        }
        if character == '$'
            && chars
                .get(index + 1)
                .is_some_and(|character| is_word(*character))
        {
            index += 1;
            continue;
        }
        output.push(character);
        index += 1;
    }
    output
}

/// Returns whether `character` may appear in an identifier.
pub(crate) fn is_word(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

/// Slices a list or a string (by characters), with clamped, exclusive bounds.
///
/// A slice covering the whole value in order returns the value itself, shared, without
/// allocating. Any other slice builds a new value, and fails with
/// [`LimitError::ForbiddenAllocation`](crate::LimitError::ForbiddenAllocation) when the
/// evaluation forbids allocations.
pub(crate) fn slice_value(
    value: &Value,
    start: Option<i64>,
    end: Option<i64>,
    step: i64,
) -> Result<Value> {
    if step == 0 {
        bail!(InvalidArgument, "A slice step cannot be zero");
    }
    let length = match value {
        Value::List { list, .. } => list.len(),
        // ASCII text has one byte per character, which saves counting them.
        Value::String(text) if text.is_ascii() => text.len(),
        Value::String(text) => text.chars().count(),
        other => bail!(Type,
            "A slice requires a list or string, got {}",
            other.diagnostic()
        ),
    } as i128;
    let reverse = step < 0;
    // i128 avoids overflow for extreme i64 bounds and steps, including i64::MIN.
    let normalize = |bound: i64| {
        let bound = bound as i128;
        let bound = if bound < 0 { length + bound } else { bound };
        if reverse {
            bound.clamp(-1, length - 1)
        } else {
            bound.clamp(0, length)
        }
    };
    let first = start
        .map(normalize)
        .unwrap_or(if reverse { length - 1 } else { 0 });
    let stop = end
        .map(normalize)
        .unwrap_or(if reverse { -1 } else { length });
    let stride = (step as i128).unsigned_abs();
    let span = if reverse { first - stop } else { stop - first };
    let count = if span > 0 { span.unsigned_abs().div_ceil(stride) as usize } else { 0 };

    if step == 1 && count as i128 == length {
        return Ok(value.clone());
    }
    if crate::err::alloc_forbidden() {
        return Err(Error::forbidden_allocation("Attempted to slice when allocations are not allowed"));
    }
    if count == 0 {
        return Ok(match value {
            Value::List { .. } => Value::List { list: List::from([]), unresolved: false },
            _ => Value::String("".into()),
        });
    }
    // The slice is not empty, so `first` is a valid position.
    let first = first as usize;
    let stride = stride.min(usize::MAX as u128) as usize;

    Ok(match value {
        Value::List { list, unresolved } => {
            let items: List = if step == 1 {
                list[first..first + count].into()
            } else if reverse {
                list[..=first].iter().rev().step_by(stride).take(count).cloned().collect()
            } else {
                list[first..].iter().step_by(stride).take(count).cloned().collect()
            };
            // A part of a resolved list is resolved.
            if *unresolved { Value::list(items) } else { Value::List { list: items, unresolved: false } }
        }
        Value::String(text) if text.is_ascii() => {
            let bytes = text.as_bytes();
            let part: String = if step == 1 {
                text[first..first + count].to_owned()
            } else if reverse {
                bytes[..=first].iter().rev().step_by(stride).take(count).map(|&byte| byte as char).collect()
            } else {
                bytes[first..].iter().step_by(stride).take(count).map(|&byte| byte as char).collect()
            };
            Value::String(part.into())
        }
        Value::String(text) => {
            let part: String = if step == 1 {
                let mut offsets = text.char_indices().map(|(offset, _)| offset).chain([text.len()]);
                let from = offsets.nth(first).unwrap_or(text.len());
                let to = offsets.nth(count - 1).unwrap_or(text.len());
                text[from..to].to_owned()
            } else if reverse {
                text.chars().rev().skip(length as usize - 1 - first).step_by(stride).take(count).collect()
            } else {
                text.chars().skip(first).step_by(stride).take(count).collect()
            };
            Value::String(part.into())
        }
        _ => unreachable!("checked when measuring the length"),
    })
}

/// Turns a possibly negative index into a position in a collection of `length` elements.
pub(crate) fn normalize_index(index: i64, length: usize) -> std::result::Result<usize, LookupError> {
    let requested = index;
    let length = length as i64;
    let index = if index < 0 { length + index } else { index };
    if index < 0 || index >= length {
        return Err(LookupError::IndexOutOfBounds { index: requested as i128, length: length as usize });
    }
    Ok(index as usize)
}

/// Applies one binary operator to two already evaluated operands.
///
/// # Errors
///
/// Returns an error for unsupported operand types, division by zero, invalid shifts, or other
/// operator-specific domain failures.
pub(crate) fn evaluate_binary(
    operator: &BinaryOperator,
    left: Value,
    right: Value,
    engine: &Engine,
) -> Result<Value> {
    if (matches!(left, Value::Obj(_)) || matches!(right, Value::Obj(_)))
        && let Some(result) = object_binary(*operator, &left, &right, engine)
    {
        return result;
    }
    match operator {
        BinaryOperator::Add => left.checked_try_add(&right, engine),
        BinaryOperator::Subtract => {
            numeric_binary(left, right, |a, b| a - b, |a, b| a.checked_sub(b))
        }
        BinaryOperator::Multiply => left.checked_try_mul(&right, engine),
        BinaryOperator::Divide => {
            let divisor = right
                .to_f64()
                .with_context(|| format!("The divisor is {}", right.diagnostic()))?;
            if divisor == 0.0 {
                bail!(ArithmeticError::DivisionByZero,
                    "Cannot divide {} by {}: division by zero",
                    left.diagnostic(),
                    right.diagnostic()
                )
            }
            let dividend = left
                .to_f64()
                .with_context(|| format!("The dividend is {}", left.diagnostic()))?;
            Ok(Value::Float(dividend / divisor))
        }
        BinaryOperator::FloorDivide => floor_divide(left, right),
        BinaryOperator::Modulo => modulo_values(left, right),
        BinaryOperator::Power => power_values(&left, &right, None),
        BinaryOperator::Equal => Ok(Value::Bool(values_equal(&left, &right))),
        BinaryOperator::NotEqual => Ok(Value::Bool(!values_equal(&left, &right))),
        BinaryOperator::StrictEqual => Ok(Value::Bool(left.strict_eq(&right))),
        BinaryOperator::StrictNotEqual => Ok(Value::Bool(!left.strict_eq(&right))),
        BinaryOperator::Less => Ok(Value::Bool(
            compare_values(&left, &right)? == Ordering::Less,
        )),
        BinaryOperator::LessEqual => Ok(Value::Bool(matches!(
            compare_values(&left, &right)?,
            Ordering::Less | Ordering::Equal
        ))),
        BinaryOperator::Greater => Ok(Value::Bool(
            compare_values(&left, &right)? == Ordering::Greater,
        )),
        BinaryOperator::GreaterEqual => Ok(Value::Bool(matches!(
            compare_values(&left, &right)?,
            Ordering::Greater | Ordering::Equal
        ))),
        BinaryOperator::In => Ok(Value::Bool(contains_value(&right, &left)?)),
        BinaryOperator::NotIn => Ok(Value::Bool(!contains_value(&right, &left)?)),
        BinaryOperator::BitAnd => bitwise_binary(left, right, "&", |a, b| a & b, None),
        BinaryOperator::BitXor => bitwise_binary(left, right, "^", |a, b| a ^ b, None),
        BinaryOperator::BitOr => bitwise_binary(left, right, "|", |a, b| a | b, None),
        BinaryOperator::Xor => Ok(Value::Bool(left.truthy()? != right.truthy()?)),
        BinaryOperator::And | BinaryOperator::Or | BinaryOperator::Coalesce => unreachable!("handled by short-circuit evaluation"),
        BinaryOperator::LeftShift => bitwise_binary(
            left, 
            right, 
            "<<", 
            |a, b| if b > u32::MAX as i64 { 0 } else { a.unbounded_shl(b as u32) },
            Some(&|_, b| b >= 0),
        ),
        BinaryOperator::RightShift => bitwise_binary(
            left, 
            right, 
            ">>", 
            |a, b| if b > u32::MAX as i64 { if a >= 0 { 0 } else { -1 } } else { a.unbounded_shr(b as u32) },
            Some(&|_, b| b >= 0),
        ),
        BinaryOperator::LogicRightShift => bitwise_binary(
            left,
            right,
            ">>>",
            |a, b| if b > u32::MAX as i64 { 0 } else { (a as u64).unbounded_shr(b as u32) as i64 },
            Some(&|_, b| b >= 0),
        ),
    }
}

/// Applies a binary operator with an object operand, through the operator methods of the
/// objects' types ([`TypeObj`](crate::TypeObj)).
///
/// `a op b` asks `a`'s type first, then, when that type does not support the operation and
/// `b` is an object of another type, `b`'s type as the right-hand operand. `x in c` asks the
/// container `c`. `!=`, `!==` and `not in` ask for `==`, `===` and `in` and negate the
/// truthiness of the answer.
///
/// Returns `None` when the built-in rules apply instead: for `xor`, which uses truthiness,
/// for `in` with a container other than an object, and for `==` and `===` that no type
/// defines, which then compare with [`TypeObj::total_cmp`](crate::TypeObj::total_cmp).
fn object_binary(operator: BinaryOperator, left: &Value, right: &Value, engine: &Engine) -> Option<Result<Value>> {
    let (positive, negate) = match operator {
        BinaryOperator::NotEqual => (BinaryOperator::Equal, true),
        BinaryOperator::StrictNotEqual => (BinaryOperator::StrictEqual, true),
        BinaryOperator::NotIn => (BinaryOperator::In, true),
        BinaryOperator::Xor => return None,
        other => (other, false),
    };
    let result = match (positive, left, right) {
        (BinaryOperator::In, needle, Value::Obj(container)) => container.try_binary_checked_r(positive, needle, engine),
        (BinaryOperator::In, _, _) => return None,
        (_, Value::Obj(a), Value::Obj(b)) => match a.try_binary_checked(positive, right, engine) {
            Err(error) if error.is_unsupported_operation() && a.type_name_str() != b.type_name_str() => {
                b.try_binary_checked_r(positive, left, engine)
            }
            other => other,
        },
        (_, Value::Obj(a), _) => a.try_binary_checked(positive, right, engine),
        (_, _, Value::Obj(b)) => b.try_binary_checked_r(positive, left, engine),
        _ => return None,
    };
    let equality = matches!(positive, BinaryOperator::Equal | BinaryOperator::StrictEqual);
    match result {
        Err(error) if equality && error.is_unsupported_operation() => None,
        Ok(value) if negate => Some(value.truthy().map(|truthy| Value::Bool(!truthy))),
        other => Some(other),
    }
}

/// Implements `range(stop)`, `range(start, stop)` and `range(start, stop, step)`, with
/// Python's semantics: integers from `start` (default 0) up to but excluding `stop`, every
/// `step` (default 1, may be negative). An empty range is not an error.
///
/// The length is computed first, in 128-bit arithmetic so it cannot overflow, and checked
/// against the memory limit before anything is allocated.
///
/// # Errors
///
/// Fails for a zero step, a wrong number of arguments, non-integer arguments, or a range too
/// large for the memory limit.
pub(crate) fn range_values(args: &[&Value], formula: &mut Engine) -> Result<Value> {
    let (start, stop, step) = match args.len() {
        1 => (0_i64, args[0].to_i64()?, 1_i64),
        2 => (args[0].to_i64()?, args[1].to_i64()?, 1_i64),
        3 => (args[0].to_i64()?, args[1].to_i64()?, args[2].to_i64()?),
        _ => return Err(Error::Arity {
            function: "range".into(), expected: ArgumentCount::Between { min: 1, max: 3 }, actual: args.len(),
        }),
    };
    if step == 0 {
        bail!(InvalidArgument, "range cannot have a zero step")
    }
    // Size the whole list up front, so an oversized range fails before allocating.
    let (start_wide, stop_wide, step_wide) = (start as i128, stop as i128, step as i128);
    let count = if step > 0 && start < stop {
        (stop_wide - start_wide + step_wide - 1) / step_wide
    } else if step < 0 && start > stop {
        (start_wide - stop_wide - step_wide - 1) / -step_wide
    } else {
        0
    };
    let mut values = formula.try_vec(usize::try_from(count).unwrap_or(usize::MAX))?;
    let mut current = start;
    if step > 0 {
        while current < stop {
            values.push(Value::Int(current));
            let check = current.checked_add(step);
            if let Some(next) = check {
                current = next;
            } else {
                break;
            }
        }
    } else {
        while current > stop {
            values.push(Value::Int(current));
            let check = current.checked_add(step);
            if let Some(next) = check {
                current = next;
            } else {
                break;
            }
        }
    }
    Ok(Value::list(values.into()))
}
/// Implements `list.pop(index)`: returns `[rest, popped]`, where `popped` is the element at
/// `i` (the last one by default) and `rest` a new list without it. Lists are immutable, so
/// the original is unchanged.
///
/// # Errors
///
/// Fails on an empty list or an index past the end.
pub(crate) fn pop_values(array: &[&Value], i: Option<usize>) -> Result<Value> {
    if array.is_empty() {
        bail!(InvalidArgument, "pop cannot be called on an empty list")
    }
    let index = i.unwrap_or(array.len() - 1);
    if index >= array.len() {
        return Err(Error::Lookup(LookupError::IndexOutOfBounds { index: index as i128, length: array.len() }));
    }
    let mut values = array.iter().map(|v| (*v).clone()).collect::<Vec<_>>();
    let popped = values.remove(index);
    Ok(Value::list(
        vec![Value::list(values.into()), popped].into(),
    ))
}

/// Applies a numeric operator, after converting compatible operands.
pub(crate) fn numeric_binary(
    left: Value,
    right: Value,
    float_operation: impl FnOnce(f64, f64) -> f64,
    int_operation: impl FnOnce(i64, i64) -> Option<i64>,
) -> Result<Value> {
    match (&left, &right) {
        (Value::Int(left), Value::Int(right)) => int_operation(*left, *right)
            .map(Value::Int)
            .ok_or_else(|| error!(ArithmeticError::Overflow, "Numeric overflow")),
        _ => Ok(Value::Float(float_operation(
            left.to_f64()?,
            right.to_f64()?,
        ))),
    }
}

/// Python-style floor division: rounds the quotient towards negative infinity.
pub(crate) fn floor_divide(left: Value, right: Value) -> Result<Value> {
    left.try_floor_div(&right)
}

/// Floor division and modulo of two integers, as in Python.
///
/// # Errors
///
/// On division by zero or overflow.
pub(crate) fn checked_floor_div_mod(lhs: i64, rhs: i64) -> Result<(i64, i64)> {
    if rhs == 0 {
        return Err(Error::Arithmetic(ArithmeticError::DivisionByZero("Division by zero in floor divmod".into())));
    }
    let mut q = lhs.checked_div(rhs).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Overflow on floor divmod".into())))?;
    let mut r = lhs.wrapping_rem(rhs);
    if r != 0 && (r < 0) != (rhs < 0) {
        // errors should not occur here because we already checked for division by zero and used wrapping arithmetic.
        q = q.checked_sub(1).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Overflow on floor divmod".into())))?;
        r = r.checked_add(rhs).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Overflow on floor divmod".into())))?;
    }
    Ok((q, r))
}

/// Floor division and modulo of two floats, as in Python.
///
/// # Errors
///
/// On division by zero.
pub(crate) fn checked_floor_div_float(lhs: f64, rhs: f64) -> Result<(f64, f64)> {
    if rhs == 0.0 {
        return Err(Error::Arithmetic(ArithmeticError::DivisionByZero("Division by zero in floor divmod".into())));
    }
    let q = (lhs / rhs).floor();
    let mut r = lhs % rhs;
    if r != 0.0 && (r < 0.0) != (rhs < 0.0) {
        r += rhs;
    }
    Ok((q, r))
}

/// Python-style remainder, with the sign of the divisor.
pub(crate) fn modulo_values(left: Value, right: Value) -> Result<Value> {
    left.try_mod(&right)
}

/// Applies one bitwise operation to two integer operands.
pub(crate) fn bitwise_binary(
    left: Value,
    right: Value,
    symbol: &str,
    operation: impl FnOnce(i64, i64) -> i64,
    constraint: Option<&dyn Fn(i64, i64) -> bool>,
) -> Result<Value> {
    let left = if let Value::Bool(val) = left {
        Value::Int(if val { 1 } else { 0 })
    } else {
        left
    };
    let right = if let Value::Bool(val) = right {
        Value::Int(if val { 1 } else { 0 })
    } else {
        right
    };
    let (Value::Int(left), Value::Int(right)) = (&left, &right) else {
        bail!(Type,
            "Cannot apply bitwise operator {symbol} to {} and {}: two integers are required",
            left.diagnostic(),
            right.diagnostic()
        )
    };
    if let Some(constraint) = constraint {
        if !constraint(*left, *right) {
            bail!(InvalidArgument,
                "Values {} and {} do not satisfy the constraint for bitwise operator {symbol}",
                left,
                right
            )
        }
    }
    Ok(Value::Int(operation(*left, *right)))
}

/// Formula equality, `==`.
pub(crate) fn values_equal(left: &Value, right: &Value) -> bool {
    left == right
}

/// Formula ordering, for the comparison operators.
pub(crate) fn compare_values(left: &Value, right: &Value) -> Result<Ordering> {
    left.partial_cmp(right).ok_or_else(|| {
        error!(Type,
            "Cannot compare {} and {}: these types have no common ordering",
            left.diagnostic(),
            right.diagnostic()
        )
    })
}

/// Formula membership, `in`.
pub(crate) fn contains_value(container: &Value, needle: &Value) -> Result<bool> {
    match container {
        Value::List { list: values, .. } => Ok(values.iter().any(|value| values_equal(value, needle))),
        Value::String(value) => match needle {
            Value::String(needle) => Ok(value.contains(needle.as_ref())),
            Value::Char(needle) => Ok(value.contains(*needle)),
            _ => bail!(Type,
                "Cannot search for {} in {}: a string can only contain a string or a character",
                needle.diagnostic(),
                container.diagnostic()
            ),
        },
        Value::Dict { dict: values, .. } => {
            Ok(values.contains_key(&Key(needle.clone())))
        },
        _ => bail!(Type,
            "Cannot search for {} in {}: the `in` operator requires a list, string, or dictionary as its container",
            needle.diagnostic(),
            container.diagnostic()
        ),
    }
}

/// Turns a string that is entirely `${expression}` into a function with no parameters
/// that evaluates the expression. Any other value is returned as it is.
///
/// # Errors
///
/// Lexical and syntax errors in the formula.
pub fn value_or_formula(
    value: Value,
) -> Result<Value> {
    match value {
        Value::String(s) => {
            match fully_wrapped_formula(&s)  {
                None => Ok(Value::String(s)),
                Some(inner) => {
                    let expr = Arc::from(strip_formula_dollars(inner).as_str());
                    let tokens = Tokenizer::new(&expr)
                        .tokenize()
                        .with_context(|| format!("Lexical error in formula '{expr}'"))?;
                    let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expr}'"))?;
                    Ok(Value::Func(Arc::new(Function::User(Closure { 
                        definition: UserFunction::new(None, Arc::from(ast)), 
                        captures: IndexMap::new().into(), 
                    }))))
                },
            }
        },
        _ => Ok(value),
    }
}

/// Compiles text with substitutions into a value that produces it.
///
/// `${expression}` and `$name` are substitutions, and `$$` is a literal `$`. Text without
/// substitutions returns a string; text that is one substitution returns a function with
/// no parameters that evaluates it, keeping the value's type; other text returns a
/// function with no parameters that formats the pieces with `list.fmt`.
///
/// # Errors
///
/// [`Error::UnclosedFormula`] for a `${` without its `}`, and lexical or syntax errors in
/// the substitutions.
pub fn split_fmt_str(text: &str) -> Result<Value> {
    let mut parts = fmt_parts(text)?;
    match parts.len() {
        0 => Ok(Value::String(Arc::from(""))),
        1 => Ok(parts.remove(0)),
        _ => Ok(Value::Func(Arc::new(Function::User(Closure::without_captures(
            UserFunction::new(None, Arc::new(fmt_call(parts))),
        ))))),
    }
}
