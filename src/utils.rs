use indexmap::IndexMap;
use rand::{Rng, RngExt};
use std::cmp::Ordering;
use std::sync::Arc;

use crate::{engine::FormulaEngine, err::{ArgumentCount, Error, Result, ResultContext, bail, error}, expr::Expr, func::{FormulaClosure, FormulaFunction, Function}, parser::{BinaryOperator, Parser, Tokenizer, is_reserved_binding}, values::{EvalKey, EvalValue}};

/// Checks if the given string is a valid identifier, consisting only of word characters (not starting with a digit) and is non-empty.
pub fn is_identifier(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if s.chars().next().map_or(false, |c| c.is_ascii_digit()) {
        return false;
    }
    for c in s.chars() {
        if !is_word(c) {
            return false;
        }
    }
    if is_reserved_binding(s) {
        return false;
    }
    true
}

/// Estimates the length of `value`'s text form (`Display`, `repr` or `display`),
/// returning `limit` as soon as the estimate reaches it.
///
/// Lists and dictionaries share their contents, so the text of a small value can be far
/// larger than its memory. Walking with an explicit stack and an early exit keeps this
/// check bounded by `limit` and safe for deeply nested values.
pub(crate) fn text_size_bound(value: &EvalValue, limit: usize) -> usize {
    // A stack of iterators keeps the walk's own memory proportional to nesting depth.
    let mut total = 0_usize;
    let mut stack: Vec<Box<dyn Iterator<Item = &EvalValue> + '_>> =
        vec![Box::new(std::iter::once(value))];
    while let Some(items) = stack.last_mut() {
        let Some(value) = items.next() else {
            stack.pop();
            continue;
        };
        let own = match value {
            EvalValue::String(text) => text.len().saturating_add(2),
            EvalValue::Array(values) => {
                stack.push(Box::new(values.iter()));
                values.len().saturating_mul(2).saturating_add(2)
            }
            EvalValue::Object(entries) => {
                stack.push(Box::new(entries.iter().flat_map(|(key, value)| [&key.0, value])));
                entries.len().saturating_mul(4).saturating_add(2)
            }
            EvalValue::Func(_) | EvalValue::Type(_) => 64,
            _ => 24,
        };
        total = total.saturating_add(own);
        if total >= limit {
            return limit;
        }
    }
    total
}

/// Attempts to convert an i64 to f64, ensuring no precision loss.
pub(crate) fn try_i64_to_f64(value: i64) -> Result<f64> {
    // Max integer f64 can represent precisely is 2^53 - 1
    const MAX_SAFE_INT: i64 = (1 << 53) - 1;
    const MIN_SAFE_INT: i64 = -MAX_SAFE_INT;

    if value >= MIN_SAFE_INT && value <= MAX_SAFE_INT {
        Ok(value as f64)
    } else {
        Err(Error::Overflow("int unrepresentable as a float".into()))
    }
}

/// Validates the number of arguments supplied to a formula function or method.
/// A function name for an error, or an empty name when allocations are forbidden.
pub(crate) fn owned_name(name: &str) -> String {
    if crate::err::alloc_forbidden() {
        String::new()
    } else {
        name.to_owned()
    }
}

pub(crate) fn expect_arity(name: &str, arguments: &[EvalValue], expected: usize) -> Result<()> {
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
        return Err(Error::NumericDomain("modulo by zero".into()));
    }
    if modulo < 0 {
        return Err(Error::NumericDomain("modulo must be positive".into()));
    }
    if exponent < 0 {
        return Err(Error::NumericDomain("exponent must be nonnegative".into()));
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

/// Raises one numeric value to another numeric power.
pub(crate) fn power_values(base: &EvalValue, exponent: &EvalValue, modulo: Option<&EvalValue>) -> Result<EvalValue> {
    let modulo = modulo.map(|m| match m {
        EvalValue::Int(value) => Ok(*value),
        _ => bail!(Type, "modulo must be an integer"),
    }).transpose()?;
    if let (EvalValue::Int(base), EvalValue::Int(exponent)) = (base, exponent) {
        if *exponent >= 0 {
            if let Some(modulo) = modulo {
                return pow_mod(*base, *exponent, modulo).map(EvalValue::Int);
            }
            let exponent = u32::try_from(*exponent)
                .map_err(|_| error!(Overflow, "The exponent for pow is too large"))?;
            return base
                .checked_pow(exponent)
                .map(EvalValue::Int)
                .ok_or_else(|| error!(Overflow, "Numeric overflow in pow"));
        }
        if modulo.is_some() {
            return Err(Error::InvalidArgument("pow's modulo must be > 0".into()))
        }
    }
    if modulo.is_some() {
        return Err(Error::InvalidArgument("pow mod is not supported for float operands".into()))
    }

    let base = match base {
        EvalValue::Int(value) => try_i64_to_f64(*value)?,
        EvalValue::Float(value) => *value,
        _ => bail!(Type, "pow base must be numeric"),
    };
    let exponent = match exponent {
        EvalValue::Int(value) => try_i64_to_f64(*value)?,
        EvalValue::Float(value) => *value,
        _ => bail!(Type, "pow exponent must be numeric"),
    };
    if base == 0.0 && exponent < 0.0 {
        bail!(NumericDomain, "pow cannot raise zero to a negative power")
    }
    if base < 0.0 && exponent.fract() != 0.0 {
        bail!(NumericDomain, "pow does not support complex results")
    }
    let result = base.powf(exponent);
    Ok(EvalValue::Float(result))
}

/// Sums numeric list values while preserving an integral result when possible.
pub(crate) fn sum_values(values: &[EvalValue]) -> Result<EvalValue> {
    let mut integer_total = 0_i64;
    let mut float_total = 0.0_f64;
    let mut has_float = false;
    for value in values {
        match value {
            EvalValue::Int(value) => {
                if has_float {
                    float_total += *value as f64;
                } else {
                    integer_total = integer_total
                        .checked_add(*value)
                        .ok_or_else(|| error!(Overflow, "Numeric overflow in sum"))?;
                }
            }
            EvalValue::Bool(value) => {
                let value = if *value { 1_i64 } else { 0_i64 };
                if has_float {
                    float_total += value as f64;
                } else {
                    integer_total = integer_total
                        .checked_add(value)
                        .ok_or_else(|| error!(Overflow, "Numeric overflow in sum"))?;
                }
            }
            EvalValue::Float(value) => {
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
        Ok(EvalValue::Float(float_total))
    } else {
        Ok(EvalValue::Int(integer_total))
    }
}

/// Multiplies numeric list values while preserving an integral result when possible.
pub(crate) fn mul_values(values: &[EvalValue]) -> Result<EvalValue> {
    let mut integer_total = 1_i64;
    let mut float_total = 1.0_f64;
    let mut has_float = false;
    for value in values {
        match value {
            EvalValue::Int(value) => {
                if has_float {
                    float_total *= *value as f64;
                } else {
                    integer_total = integer_total
                        .checked_mul(*value)
                        .ok_or_else(|| error!(Overflow, "Numeric overflow in mul"))?;
                }
            }
            EvalValue::Bool(value) => {
                let value = if *value { 1_i64 } else { 0_i64 };
                if has_float {
                    float_total *= value as f64;
                } else {
                    integer_total = integer_total
                        .checked_mul(value)
                        .ok_or_else(|| error!(Overflow, "Numeric overflow in mul"))?;
                }
            }
            EvalValue::Float(value) => {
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
        Ok(EvalValue::Float(float_total))
    } else {
        Ok(EvalValue::Int(integer_total))
    }
}

/// Returns the position of the first occurrence of `needle` in `haystack`, counted in
/// characters (not bytes), or `null` when it does not occur.
pub(crate) fn indexof_str(haystack: &str, needle: &str) -> EvalValue {
    if let Some(index) = haystack.find(needle) {
        let scalar_index = haystack[..index].chars().count();
        EvalValue::Int(scalar_index as i64)
    } else {
        EvalValue::Null
    }
}
/// Returns the key of the first entry (in insertion order) whose value equals `needle` with
/// formula `==`, or `null` when there is none.
pub(crate) fn indexof_object(haystack: &IndexMap<EvalKey, EvalValue>, needle: &EvalValue) -> EvalValue {
    for (key, value) in haystack.iter() {
        if value == needle {
            return key.0.clone();
        }
    }
    EvalValue::Null
}
/// Pairs up the lists element by element: the result's `i`-th row is a list of the `i`-th
/// element of every input. It stops at the shortest input, and an empty input list of lists
/// gives an empty result.
pub(crate) fn zip_arrays(arrays: &[Arc<[EvalValue]>]) -> EvalValue {
    let mut res = Vec::new();
    let mut its = arrays.iter().map(|array| array.iter()).collect::<Vec<_>>();
    loop {
        let mut row = Vec::new();
        for it in &mut its {
            if let Some(value) = it.next() {
                row.push(value.clone());
            } else {
                return EvalValue::Array(res.into());
            }
        }
        res.push(EvalValue::Array(row.into()));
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
pub(crate) fn get_path(obj: &EvalValue, path: &[&str], default: Option<EvalValue>) -> Result<EvalValue> {
    if path.is_empty() {
        return Ok(obj.clone());
    }
    match (obj, path[0].parse::<usize>()) {
        (EvalValue::Array(values), Ok(index)) => {
            if let Some(value) = values.get(index) {
                get_path(value, &path[1..], default)
            } else {
                default.ok_or_else(|| Error::IndexOutOfBounds { index: index as i128, length: values.len() })
            }
        }
        (EvalValue::Object(values), Err(_)) => {
            let key = EvalKey(EvalValue::String(path[0].into())); 
            if let Some(value) = values.get(&key) {
                get_path(value, &path[1..], default)
            } else {
                default.ok_or_else(|| Error::UnknownKey { key: path[0].to_owned() })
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
pub(crate) fn has_path(obj: &EvalValue, path: &[&str]) -> bool {
    if path.is_empty() {
        return true;
    }
    match (obj, path[0].parse::<usize>()) {
        (EvalValue::Array(values), Ok(index)) => values
            .get(index)
            .map_or(false, |value| has_path(value, &path[1..])),
        (EvalValue::Object(values), Err(_)) => values
            .get(&EvalKey(EvalValue::String(path[0].into())))
            .map_or(false, |value| has_path(value, &path[1..])),
        _ => false,
    }
}
/// Shuffles `values` in place with the Fisher-Yates algorithm, so every order is equally
/// likely and the result depends only on the engine's RNG state.
pub(crate) fn shuffle(values: &mut [EvalValue], rng: &mut impl Rng) {
    for i in (1..values.len()).rev() {
        let j = rng.random_range(0..=i);
        values.swap(i, j);
    }
}
/// Returns the smallest (`ord == Less`) or largest (`ord == Greater`) of `values` by formula
/// ordering. On ties the first one wins. A value that cannot be compared with the current
/// best (NaN, or a value of another type) is skipped rather than reported.
///
/// # Errors
///
/// Fails when `values` is empty.
pub(crate) fn minmax(values: &[EvalValue], ord: Ordering) -> Result<EvalValue> {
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

/// Parses a formula expression without evaluating it.
///
/// An optional outer `${...}` wrapper is accepted. This is used while loading declared
/// functions and by authoring tools that need syntax validation without a runtime environment.
///
/// # Errors
///
/// Returns tokenizer or parser errors for malformed input.
pub fn validate_formula_syntax(expression: &str) -> Result<()> {
    let expression = full_formula(expression).unwrap_or(expression);
    let expression = strip_formula_dollars(expression);
    let tokens = Tokenizer::new(&expression)
        .tokenize()
        .with_context(|| format!("Lexical error in formula '{expression}'"))?;
    Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expression}'"))?;
    Ok(())
}

/// Parses the next expression, stopping when the grammar cannot extend it.
///
/// Returns the expression and the zero-based byte offset immediately after
/// its last token. 
/// The offset counts UTF-8 bytes, not Unicode scalar values.
/// Text following the expression does not need to be valid formula syntax.
///
/// # Errors
///
/// Returns an error for an empty or invalid expression, including an incomplete
/// continuation such as `a +` or `a(`.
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

/// Returns whether a text contains at least one unescaped formula substitution.
pub fn has_formula_substitution(text: &str) -> bool {
    let chars = text.chars().collect::<Vec<_>>();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] != '$' {
            index += 1;
            continue;
        }
        if chars.get(index + 1) == Some(&'$') {
            index += 2;
            continue;
        }
        if chars.get(index + 1) == Some(&'{') {
            return true;
        }
        if chars.get(index + 1).copied().map(is_word).unwrap_or(false) {
            return true;
        }
        index += 1;
    }
    false
}

/// Extracts the expression from a string that consists entirely of one formula.
/// 
/// Leading and trailing whitespace is allowed outside the formula, but only if it is not wrapped in `${...}`, in which case the delimiters must be at the very start and end of the string.
///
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
/// Extracts the expression from a string that consists entirely of one formula.
/// 
/// Only considers formulas that are fully wrapped in `${...}`.
///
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

/// Finds the closing quote of a string whose entire contents are one `${...}` formula.
///
/// Embedded formulas can use the same quote character for the outer
/// formula-language string and for literals inside the embedded formula, such
/// as `'${status == 'ready'}'`. The `${...}` delimiters make the intended outer
/// boundary unambiguous, so the tokenizer can preserve the complete formula
/// string instead of stopping at its first inner quote.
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

/// Finds the closing delimiter of an inline formula while ignoring dictionary braces and strings.
pub(crate) fn find_formula_end(chars: &[char], start: usize) -> Option<usize> {
    let mut brace_depth = 0_usize;
    let mut quote = None;
    let mut escaped = false;
    for (index, character) in chars.iter().copied().enumerate().skip(start) {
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

/// Converts an iterable value into rows suitable for comprehension variable binding.
pub(crate) fn comprehension_rows(iterable: EvalValue, target_count: usize) -> Result<Arc<[Arc<[EvalValue]>]>> {
    match (iterable, target_count) {
        (EvalValue::Array(values), 1) => Ok(values.into_iter().map(|value| vec![value.clone()].into()).collect::<Arc<[Arc<[EvalValue]>]>>()),
        (EvalValue::Array(values), _) => values
            .iter()
            .map(|value| match value {
                EvalValue::Array(row) => Ok(row.clone()),
                _ => bail!(Type, "List unpacking requires nested lists"),
            })
            .collect(),
        (EvalValue::Object(values), 1) => Ok(values
            .keys()
            .map(|key| vec![key.0.clone()].into())
            .collect::<Arc<[Arc<[EvalValue]>]>>()),
        (EvalValue::Object(values), 2) => Ok(values
            .iter()
            .map(|(key, value)| vec![key.0.clone(), value.clone()].into())
            .collect::<Arc<[Arc<[EvalValue]>]>>()),
        (EvalValue::Object(_), expected) => bail!(InvalidArgument,
            "A dictionary can be iterated with one variable (key) or two variables (key, value), not {expected}"
        ),
        (EvalValue::String(value), 1) => Ok(value
            .chars()
            .map(|character| vec![EvalValue::String(Arc::from(character.to_string()))].into())
            .collect::<Arc<[Arc<[EvalValue]>]>>()),
        (EvalValue::String(_), _) => {
            bail!(InvalidArgument, "A string can only be iterated with one variable")
        }
        (value, _) => bail!(Type,
            "A comprehension cannot iterate over {}: a list, dictionary, or string is required",
            value.diagnostic()
        ),
    }
}

/// Rounds a number using Python-compatible halfway-to-even semantics.
pub(crate) fn python_round(value: f64, digits: i64) -> Result<f64> {
    let digits = i32::try_from(digits).map_err(|_| error!(InvalidArgument, "Number of decimal places out of range"))?;
    let factor = 10_f64.powi(digits);
    
    if !factor.is_finite() || factor == 0.0 {
        bail!(InvalidArgument, "Number of decimal places out of range")
    }
    let scaled = value * factor;
    if !scaled.is_finite() {
        bail!(NumericDomain, "Cannot round this value")
    }
    // let floor = scaled.floor();
    // let fraction = scaled - floor;
    // let tolerance = f64::EPSILON * scaled.abs().max(1.0) * 4.0;
    let rounded = scaled.round_ties_even();
    Ok(rounded / factor)
}

/// Removes optional formula sigils from a variable reference.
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

/// Returns whether a character may participate in an identifier.
pub(crate) fn is_word(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

/// Extracts a list or Unicode-character string slice with clamped, exclusive bounds.
pub(crate) fn slice_value(
    value: &EvalValue,
    start: Option<i64>,
    end: Option<i64>,
    step: i64,
) -> Result<EvalValue> {
    if step == 0 {
        bail!(InvalidArgument, "A slice step cannot be zero");
    }
    let characters;
    let length = match value {
        EvalValue::Array(values) => {
            characters = Vec::new();
            values.len()
        }
        EvalValue::String(text) => {
            characters = text.chars().collect::<Vec<_>>();
            characters.len()
        }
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
    let mut index = start
        .map(normalize)
        .unwrap_or(if reverse { length - 1 } else { 0 });
    let stop = end
        .map(normalize)
        .unwrap_or(if reverse { -1 } else { length });
    let mut values = Vec::new();
    let mut text = String::new();
    while if reverse { index > stop } else { index < stop } {
        match value {
            EvalValue::Array(source) => values.push(source[index as usize].clone()),
            EvalValue::String(_) => text.push(characters[index as usize]),
            _ => unreachable!(),
        }
        index += step as i128;
    }
    Ok(match value {
        EvalValue::Array(_) => EvalValue::Array(values.into()),
        _ => EvalValue::String(text.into()),
    })
}

/// Normalizes a possibly negative index against a collection length.
pub(crate) fn normalize_index(index: i64, length: usize) -> Result<usize> {
    let requested = index;
    let length = length as i64;
    let index = if index < 0 { length + index } else { index };
    if index < 0 || index >= length {
        return Err(Error::IndexOutOfBounds { index: requested as i128, length: length as usize });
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
    left: EvalValue,
    right: EvalValue,
    engine: &FormulaEngine,
) -> Result<EvalValue> {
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
                bail!(DivisionByZero,
                    "Cannot divide {} by {}: division by zero",
                    left.diagnostic(),
                    right.diagnostic()
                )
            }
            let dividend = left
                .to_f64()
                .with_context(|| format!("The dividend is {}", left.diagnostic()))?;
            Ok(EvalValue::Float(dividend / divisor))
        }
        BinaryOperator::FloorDivide => floor_divide(left, right),
        BinaryOperator::Modulo => modulo_values(left, right),
        BinaryOperator::Power => power_values(&left, &right, None),
        BinaryOperator::Equal => Ok(EvalValue::Bool(values_equal(&left, &right))),
        BinaryOperator::NotEqual => Ok(EvalValue::Bool(!values_equal(&left, &right))),
        BinaryOperator::StrictEqual => Ok(EvalValue::Bool(left.strict_eq(&right))),
        BinaryOperator::StrictNotEqual => Ok(EvalValue::Bool(!left.strict_eq(&right))),
        BinaryOperator::Less => Ok(EvalValue::Bool(
            compare_values(&left, &right)? == Ordering::Less,
        )),
        BinaryOperator::LessEqual => Ok(EvalValue::Bool(matches!(
            compare_values(&left, &right)?,
            Ordering::Less | Ordering::Equal
        ))),
        BinaryOperator::Greater => Ok(EvalValue::Bool(
            compare_values(&left, &right)? == Ordering::Greater,
        )),
        BinaryOperator::GreaterEqual => Ok(EvalValue::Bool(matches!(
            compare_values(&left, &right)?,
            Ordering::Greater | Ordering::Equal
        ))),
        BinaryOperator::In => Ok(EvalValue::Bool(contains_value(&right, &left)?)),
        BinaryOperator::NotIn => Ok(EvalValue::Bool(!contains_value(&right, &left)?)),
        BinaryOperator::BitAnd => bitwise_binary(left, right, "&", |a, b| a & b, None),
        BinaryOperator::BitXor => bitwise_binary(left, right, "^", |a, b| a ^ b, None),
        BinaryOperator::BitOr => bitwise_binary(left, right, "|", |a, b| a | b, None),
        BinaryOperator::Xor => Ok(EvalValue::Bool(left.truthy() != right.truthy())),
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
pub(crate) fn range_values(args: &[&EvalValue], formula: &mut FormulaEngine) -> Result<EvalValue> {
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
            values.push(EvalValue::Int(current));
            let check = current.checked_add(step);
            if let Some(next) = check {
                current = next;
            } else {
                break;
            }
        }
    } else {
        while current > stop {
            values.push(EvalValue::Int(current));
            let check = current.checked_add(step);
            if let Some(next) = check {
                current = next;
            } else {
                break;
            }
        }
    }
    Ok(EvalValue::Array(values.into()))
}
/// Implements `list.pop(index)`: returns `[rest, popped]`, where `popped` is the element at
/// `i` (the last one by default) and `rest` a new list without it. Lists are immutable, so
/// the original is unchanged.
///
/// # Errors
///
/// Fails on an empty list or an index past the end.
pub(crate) fn pop_values(array: &[&EvalValue], i: Option<usize>) -> Result<EvalValue> {
    if array.is_empty() {
        bail!(InvalidArgument, "pop cannot be called on an empty list")
    }
    let index = i.unwrap_or(array.len() - 1);
    if index >= array.len() {
        return Err(Error::IndexOutOfBounds { index: index as i128, length: array.len() });
    }
    let mut values = array.iter().map(|v| (*v).clone()).collect::<Vec<_>>();
    let popped = values.remove(index);
    Ok(EvalValue::Array(
        vec![EvalValue::Array(values.into()), popped].into(),
    ))
}

/// Applies a numeric binary operator after coercing compatible operands.
pub(crate) fn numeric_binary(
    left: EvalValue,
    right: EvalValue,
    float_operation: impl FnOnce(f64, f64) -> f64,
    int_operation: impl FnOnce(i64, i64) -> Option<i64>,
) -> Result<EvalValue> {
    match (&left, &right) {
        (EvalValue::Int(left), EvalValue::Int(right)) => int_operation(*left, *right)
            .map(EvalValue::Int)
            .ok_or_else(|| error!(Overflow, "Numeric overflow")),
        _ => Ok(EvalValue::Float(float_operation(
            left.to_f64()?,
            right.to_f64()?,
        ))),
    }
}

/// Performs Python-style floor division and reports division by zero.
pub(crate) fn floor_divide(left: EvalValue, right: EvalValue) -> Result<EvalValue> {
    left.try_floor_div(&right)
}

/// Computes the floor division and modulo of two integers, returning an error if division by zero or overflow occurs.
pub(crate) fn checked_floor_div_mod(lhs: i64, rhs: i64) -> Result<(i64, i64)> {
    if rhs == 0 {
        return Err(Error::DivisionByZero("Division by zero in floor divmod".into()));
    }
    let mut q = lhs.checked_div(rhs).ok_or_else(|| Error::Overflow("Overflow on floor divmod".into()))?;
    let mut r = lhs.wrapping_rem(rhs);
    if r != 0 && (r < 0) != (rhs < 0) {
        // errors should not occur here because we already checked for division by zero and used wrapping arithmetic.
        q = q.checked_sub(1).ok_or_else(|| Error::Overflow("Overflow on floor divmod".into()))?;
        r = r.checked_add(rhs).ok_or_else(|| Error::Overflow("Overflow on floor divmod".into()))?;
    }
    Ok((q, r))
}

/// Computes the floor division and modulo of two floating-point numbers, returning an error if division by zero occurs.
/// follows Python's floor division and modulo rules.
pub(crate) fn checked_floor_div_float(lhs: f64, rhs: f64) -> Result<(f64, f64)> {
    if rhs == 0.0 {
        return Err(Error::DivisionByZero("Division by zero in floor divmod".into()));
    }
    let q = (lhs / rhs).floor();
    let mut r = lhs % rhs;
    if r != 0.0 && (r < 0.0) != (rhs < 0.0) {
        r += rhs;
    }
    Ok((q, r))
}

/// Computes a Python-style remainder and reports invalid operands.
pub(crate) fn modulo_values(left: EvalValue, right: EvalValue) -> Result<EvalValue> {
    left.try_mod(&right)
}

/// Applies one bitwise operation to two integer operands.
pub(crate) fn bitwise_binary(
    left: EvalValue,
    right: EvalValue,
    symbol: &str,
    operation: impl FnOnce(i64, i64) -> i64,
    constraint: Option<&dyn Fn(i64, i64) -> bool>,
) -> Result<EvalValue> {
    let left = if let EvalValue::Bool(val) = left {
        EvalValue::Int(if val { 1 } else { 0 })
    } else {
        left
    };
    let right = if let EvalValue::Bool(val) = right {
        EvalValue::Int(if val { 1 } else { 0 })
    } else {
        right
    };
    let (EvalValue::Int(left), EvalValue::Int(right)) = (&left, &right) else {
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
    Ok(EvalValue::Int(operation(*left, *right)))
}

/// Compares evaluated values using formula-language equality semantics.
pub(crate) fn values_equal(left: &EvalValue, right: &EvalValue) -> bool {
    left == right
}

/// Orders compatible evaluated values for comparison operators.
pub(crate) fn compare_values(left: &EvalValue, right: &EvalValue) -> Result<Ordering> {
    left.partial_cmp(right).ok_or_else(|| {
        error!(Type,
            "Cannot compare {} and {}: these types have no common ordering",
            left.diagnostic(),
            right.diagnostic()
        )
    })
}

/// Tests membership using formula-language equality semantics.
pub(crate) fn contains_value(container: &EvalValue, needle: &EvalValue) -> Result<bool> {
    match container {
        EvalValue::Array(values) => Ok(values.iter().any(|value| values_equal(value, needle))),
        EvalValue::String(value) => match needle {
            EvalValue::String(needle) => Ok(value.contains(needle.as_ref())),
            _ => bail!(Type,
                "Cannot search for {} in {}: a string can only contain another string",
                needle.diagnostic(),
                container.diagnostic()
            ),
        },
        EvalValue::Object(values) => {
            Ok(values.contains_key(&EvalKey(needle.clone())))
        },
        _ => bail!(Type,
            "Cannot search for {} in {}: the `in` operator requires a list, string, or dictionary as its container",
            needle.diagnostic(),
            container.diagnostic()
        ),
    }
}

/*
/// Returns the current value except in the case it is a formula string, in which case it is parsed and transformed into a no argument function.
/// Only considers formulas strings that are fully wrapped in `${...}`.
pub(crate) fn value_or_formula(
    value: EvalValue,
) -> Result<EvalValue> {
    match value {
        EvalValue::String(s) => {
            match fully_wrapped_formula(&s)  {
                None => Ok(EvalValue::String(s)),
                Some(inner) => {
                    let expr = Arc::from(strip_formula_dollars(inner).as_str());
                    let tokens = Tokenizer::new(&expr)
                        .tokenize()
                        .with_context(|| format!("Lexical error in formula '{expr}'"))?;
                    let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expr}'"))?;
                    Ok(EvalValue::Func(Arc::new(Function::User(FormulaClosure { 
                        definition: FormulaFunction::new(None, Arc::from(ast)), 
                        captures: IndexMap::new().into(), 
                    }))))
                },
            }
        },
        _ => Ok(value),
    }
}
*/

/// Split a string into a vector of alternating literal and formula segments, preserving the original text.
/// and returns a function that will evaluate the formula segments and concatenate the results with the literal segments.
/// Or returns a str if there are no formula segments.
pub fn split_fmt_str(text: &str) -> Result<EvalValue>{
    let mut segments = Vec::new();
    let chars = text.chars().collect::<Vec<_>>();
    let mut current_segment = String::new();
    let mut index = 0;

    while index < chars.len() {
        if chars[index] != '$' {
            current_segment.push(chars[index]);
            index += 1;
            continue;
        }

        if chars.get(index + 1) == Some(&'$') {
            current_segment.push('$');
            index += 2;
            continue;
        }

        if chars.get(index + 1) == Some(&'{') {
            let Some(end) = find_formula_end(&chars, index + 2) else {
                current_segment.push('$');
                index += 1;
                continue;
            };
            let expression: String = chars[index + 2..end].iter().collect();
            let expression = strip_formula_dollars(&expression);
            
            if !current_segment.is_empty() {
                segments.push(EvalValue::String(Arc::from(current_segment)));
                current_segment = String::new();
            }
            let tokens = Tokenizer::new(&expression)
                .tokenize()
                .with_context(|| format!("Lexical error in formula '{expression}'"))?;
            let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expression}'"))?;
            segments.push(EvalValue::Func(Arc::new(Function::User(FormulaClosure {
                definition: FormulaFunction::new(None, Arc::from(ast)),
                captures: IndexMap::new().into(),
            }))));

            index = end + 1;
            continue;
        }

        let mut end = index + 1;
        while end < chars.len() && is_word(chars[end]) {
            end += 1;
        }
        if end == index + 1 {
            current_segment.push('$');
            index += 1;
            continue;
        }

        let name: String = chars[index + 1..end].iter().collect();
        let formulastr = format!("{name}");
        let tokens = Tokenizer::new(&formulastr)
            .tokenize()
            .with_context(|| format!("Lexical error in formula '{formulastr}'"))?;
        let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{formulastr}'"))?;
        let func = EvalValue::Func(Arc::new(Function::User(FormulaClosure {
            definition: FormulaFunction::new(None, Arc::from(ast)),
            captures: IndexMap::new().into(),
        })));
        if !current_segment.is_empty() {
            segments.push(EvalValue::String(Arc::from(current_segment)));
            current_segment = String::new();
        }
        segments.push(func);
        index = end;
    }

    if !current_segment.is_empty() {
        segments.push(EvalValue::String(Arc::from(current_segment)));
    }

    if segments.iter().all(|s| if let EvalValue::String(_) = s {true} else {false}) {
        let concatenated = segments.iter().map(|s| if let EvalValue::String(s) = s {s.clone()} else {Arc::from("")}).collect::<Vec<_>>().join("");
        //println!("Resolved string: {}", concatenated);
        Ok(EvalValue::String(Arc::from(concatenated)))
    } else {
        if segments.len() == 1 { // If there is only one segment, return it directly without creating a function.
            //println!("Resolved single segment: {}", segments[0]);
            return Ok(segments[0].clone());
        }
        let segments = EvalValue::Array(Arc::from(segments));
        let body = Expr::Call(
            Arc::new(Expr::Get(
                Arc::new(Expr::Literal(segments)),
                "fmt".into(),
            )),
            Arc::from([]),
        );
        let func = EvalValue::Func(Arc::new(Function::User(FormulaClosure {
            definition: FormulaFunction::new(None, Arc::from(body)),
            captures: IndexMap::new().into(),
        })));
        //println!("Resolved function: {}", func);
        Ok(func)
    }
}