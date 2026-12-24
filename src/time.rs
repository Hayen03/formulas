//! Date and time built-ins, gathered in the `time` namespace: `time::date(...)`.
//!
//! An instant is an int: milliseconds since the Unix epoch (1970-01-01 00:00 UTC). A time of
//! day or a duration is an int of milliseconds too, so `time::date(2026, 12, 24) +
//! time::time(18, 30)` is Christmas Eve at 18:30. Every function works in UTC.

use std::sync::Arc;

use indexmap::IndexMap;

use crate::engine::Engine;
use crate::env::Env;
use crate::err::{Result, bail};
use crate::func::Function;
use crate::utils::{expect_arity, expect_arity_between};
use crate::values::{Key, Value};

const MS_PER_SECOND: i64 = 1_000;
const MS_PER_MINUTE: i64 = 60 * MS_PER_SECOND;
const MS_PER_HOUR: i64 = 60 * MS_PER_MINUTE;
const MS_PER_DAY: i64 = 24 * MS_PER_HOUR;

/// The globals of the `time` namespace.
pub(crate) fn functions() -> IndexMap<Arc<str>, Value> {
    let namespace = crate::namespace::from_static(&["time"]);
    let mut entries = IndexMap::new();
    for (name, func) in [
        ("date", date as fn(&[Value], &mut Engine, &Env) -> Result<Value>),
        ("from_parts", from_parts),
        ("time", time),
        ("duration", duration),
        ("weeks", weeks),
        ("days", days),
        ("hours", hours),
        ("minutes", minutes),
        ("seconds", seconds),
        ("year", year),
        ("month", month),
        ("day", day),
        ("hour", hour),
        ("minute", minute),
        ("second", second),
        ("millisecond", millisecond),
        ("weekday", weekday),
        ("yearday", yearday),
        ("date_of", date_of),
        ("time_of", time_of),
        ("to_parts", to_parts),
        ("add_months", add_months),
        ("add_years", add_years),
        ("days_in_month", days_in_month_of),
        ("is_leap_year", is_leap_year_of),
        ("fmtdt", fmtdt),
        ("now", now),
        ("parse", parse),
    ] {
        let name: Arc<str> = name.into();
        let function = Function::Builtin { namespace: namespace.clone(), name: name.clone(), ty: None, func: Arc::new(func) };
        entries.insert(name, Value::Func(Arc::new(function)));
    }
    entries
}

/// Returns whether `year` is a leap year in the proleptic Gregorian calendar.
fn is_leap_year(year: i64) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// The number of days in `month` (1 to 12) of `year`.
fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if is_leap_year(year) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Days from 1970-01-01 to the given date of the proleptic Gregorian calendar, negative
/// before it. Howard Hinnant's `days_from_civil`: years count from March, so the leap day
/// ends the year, and eras of 400 years repeat exactly.
fn days_from_civil(year: i64, month: i64, day: i64) -> i128 {
    let year = year as i128 - i128::from(month <= 2);
    let era = year.div_euclid(400);
    let year_of_era = year.rem_euclid(400);
    let month_from_march = (month as i128 + 9) % 12;
    let day_of_year = (153 * month_from_march + 2) / 5 + day as i128 - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// Checks that `value`, the `name` part, lies in `min..=max`.
fn check_part(function: &str, name: &str, value: i64, min: i64, max: i64) -> Result<i64> {
    if !(min..=max).contains(&value) {
        bail!(InvalidArgument, "{function}: the {name} must be between {min} and {max}, got {value}");
    }
    Ok(value)
}

/// Milliseconds since midnight for a time of day, after checking each part.
fn time_of_day(function: &str, hour: i64, minute: i64, second: i64, millisecond: i64) -> Result<i64> {
    let hour = check_part(function, "hour", hour, 0, 23)?;
    let minute = check_part(function, "minute", minute, 0, 59)?;
    let second = check_part(function, "second", second, 0, 59)?;
    let millisecond = check_part(function, "millisecond", millisecond, 0, 999)?;
    Ok(hour * MS_PER_HOUR + minute * MS_PER_MINUTE + second * MS_PER_SECOND + millisecond)
}

/// The instant of a date and time of day in UTC, after checking each part.
///
/// # Errors
///
/// `InvalidArgument` for a part out of its range, such as February 30th, and
/// [`ArithmeticError::Overflow`](crate::ArithmeticError::Overflow) for a year so far away that
/// the instant does not fit an int.
fn instant(function: &str, parts: [i64; 7]) -> Result<Value> {
    let [year, month, day, hour, minute, second, millisecond] = parts;
    let month = check_part(function, "month", month, 1, 12)?;
    let day = check_part(function, "day", day, 1, days_in_month(year, month))?;
    let time = time_of_day(function, hour, minute, second, millisecond)?;
    let instant = days_from_civil(year, month, day) * MS_PER_DAY as i128 + time as i128;
    match i64::try_from(instant) {
        Ok(instant) => Ok(Value::Int(instant)),
        Err(_) => bail!(ArithmeticError::Overflow, "{function}: the year {year} is too far from 1970 for an instant"),
    }
}

/// `time::date(year, month, day, hour, minute, second, millisecond)`: the instant of that date
/// and time in UTC, in milliseconds since the Unix epoch. The time arguments are optional and
/// count as 0. Arguments are converted with [`Value::to_i64`].
///
/// # Errors
///
/// Fails for fewer than 3 or more than 7 arguments, for a part out of its range (months 1 to
/// 12, days within the month, hours 0 to 23, minutes and seconds 0 to 59, milliseconds 0 to
/// 999), and for a year too far from 1970.
pub fn date(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity_between("time::date", arguments.len(), 3, 7)?;
    let mut parts = [0; 7];
    for (part, argument) in parts.iter_mut().zip(arguments) {
        *part = argument.to_i64()?;
    }
    instant("time::date", parts)
}

/// The keys of `time::from_parts`, in the order of [`date`]'s arguments, with their defaults:
/// the Unix epoch.
const PARTS: [(&str, i64); 7] = [
    ("year", 1970),
    ("month", 1),
    ("day", 1),
    ("hour", 0),
    ("minute", 0),
    ("second", 0),
    ("millisecond", 0),
];

/// `time::from_parts({"year": y, "month": m, ...})`: like [`date`], with the parts named. The
/// keys are `year`, `month`, `day`, `hour`, `minute`, `second` and `millisecond`; a missing
/// one keeps its value in the Unix epoch (1970, month 1, day 1, 0 for the others).
///
/// # Errors
///
/// Fails unless the argument is a dictionary, for a key that is not a part, and as [`date`]
/// does.
pub fn from_parts(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("time::from_parts", arguments, 1)?;
    let Value::Dict { dict: entries, .. } = &arguments[0] else {
        bail!(Type, "time::from_parts requires a dictionary, got {}", arguments[0].diagnostic());
    };
    let mut parts = PARTS.map(|(_, default)| default);
    for (key, value) in entries.iter() {
        let index = match &key.0 {
            Value::String(name) => PARTS.iter().position(|(part, _)| *part == name.as_ref()),
            _ => None,
        };
        let Some(index) = index else {
            bail!(InvalidArgument,
                "time::from_parts: unknown part {}, expected year, month, day, hour, minute, second or millisecond",
                key.0.diagnostic()
            );
        };
        parts[index] = value.to_i64()?;
    }
    instant("time::from_parts", parts)
}

/// `time::time(hour, minute, second, millisecond)`: a time of day, in milliseconds since
/// midnight. Every argument but the hour is optional and counts as 0. Add it to a date for an
/// instant at that time. Arguments are converted with [`Value::to_i64`].
///
/// # Errors
///
/// Fails for no argument or more than 4, and for a part out of its range.
pub fn time(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity_between("time::time", arguments.len(), 1, 4)?;
    let mut parts = [0; 4];
    for (part, argument) in parts.iter_mut().zip(arguments) {
        *part = argument.to_i64()?;
    }
    let [hour, minute, second, millisecond] = parts;
    Ok(Value::Int(time_of_day("time::time", hour, minute, second, millisecond)?))
}

/// The parts of `instant` in UTC: year, month, day, hour, minute, second and millisecond.
/// Howard Hinnant's `civil_from_days`, the inverse of [`days_from_civil`].
fn parts_of(instant: i64) -> [i64; 7] {
    let days = instant.div_euclid(MS_PER_DAY);
    let time = instant.rem_euclid(MS_PER_DAY);
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted - era * 146_097;
    let year_of_era = (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = if month_from_march < 10 { month_from_march + 3 } else { month_from_march - 9 };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    [
        year,
        month,
        day,
        time / MS_PER_HOUR,
        time % MS_PER_HOUR / MS_PER_MINUTE,
        time % MS_PER_MINUTE / MS_PER_SECOND,
        time % MS_PER_SECOND,
    ]
}

/// The ISO weekday of `instant` in UTC: 1 for Monday to 7 for Sunday.
fn weekday_of(instant: i64) -> i64 {
    // 1970-01-01 was a Thursday.
    (instant.div_euclid(MS_PER_DAY) + 3).rem_euclid(7) + 1
}

/// The day of the year of `instant` in UTC, from 1 for January 1st.
fn yearday_of(instant: i64) -> i64 {
    let year = parts_of(instant)[0];
    (instant.div_euclid(MS_PER_DAY) as i128 - days_from_civil(year, 1, 1)) as i64 + 1
}

/// Reads the single int argument of `function`, converted with [`Value::to_i64`].
fn single_int(function: &str, arguments: &[Value]) -> Result<i64> {
    expect_arity(function, arguments, 1)?;
    arguments[0].to_i64()
}

/// `time::duration(days, hours, minutes, seconds, milliseconds)`: a duration in milliseconds.
/// Every argument but the days is optional and counts as 0. The parts are unbounded and may
/// be negative: `time::duration(0, 36)` is a day and a half. Arguments are converted with
/// [`Value::to_i64`].
///
/// # Errors
///
/// Fails for no argument or more than 5, and with
/// [`ArithmeticError::Overflow`](crate::ArithmeticError::Overflow) when the duration does not
/// fit an int.
pub fn duration(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity_between("time::duration", arguments.len(), 1, 5)?;
    let mut total: i64 = 0;
    for (unit, argument) in [MS_PER_DAY, MS_PER_HOUR, MS_PER_MINUTE, MS_PER_SECOND, 1].into_iter().zip(arguments) {
        let part = argument.to_i64()?;
        match part.checked_mul(unit).and_then(|part| total.checked_add(part)) {
            Some(sum) => total = sum,
            None => bail!(ArithmeticError::Overflow, "time::duration: the duration does not fit an int"),
        }
    }
    Ok(Value::Int(total))
}

/// Defines a built-in that counts the whole `unit`s in a duration, rounding toward zero.
macro_rules! duration_total {
    ($(#[$doc:meta])* $name:ident, $label:literal, $unit:expr) => {
        $(#[$doc])*
        pub fn $name(
            arguments: &[Value],
            _formula: &mut Engine,
            _env: &Env,
        ) -> Result<Value> {
            Ok(Value::Int(single_int($label, arguments)? / $unit))
        }
    };
}

duration_total!(
    /// `time::weeks(duration)`: the whole weeks in a duration of milliseconds, rounded toward zero.
    weeks, "time::weeks", 7 * MS_PER_DAY
);
duration_total!(
    /// `time::days(duration)`: the whole days in a duration of milliseconds, rounded toward zero.
    days, "time::days", MS_PER_DAY
);
duration_total!(
    /// `time::hours(duration)`: the whole hours in a duration of milliseconds, rounded toward zero.
    hours, "time::hours", MS_PER_HOUR
);
duration_total!(
    /// `time::minutes(duration)`: the whole minutes in a duration of milliseconds, rounded toward zero.
    minutes, "time::minutes", MS_PER_MINUTE
);
duration_total!(
    /// `time::seconds(duration)`: the whole seconds in a duration of milliseconds, rounded toward zero.
    seconds, "time::seconds", MS_PER_SECOND
);

/// Defines a built-in that reads one part of an instant, in UTC.
macro_rules! instant_part {
    ($(#[$doc:meta])* $name:ident, $label:literal, $read:expr) => {
        $(#[$doc])*
        pub fn $name(
            arguments: &[Value],
            _formula: &mut Engine,
            _env: &Env,
        ) -> Result<Value> {
            let read: fn(i64) -> i64 = $read;
            Ok(Value::Int(read(single_int($label, arguments)?)))
        }
    };
}

instant_part!(
    /// `time::year(instant)`: the year of an instant, in UTC.
    year, "time::year", |instant| parts_of(instant)[0]
);
instant_part!(
    /// `time::month(instant)`: the month of the year of an instant, 1 to 12, in UTC.
    month, "time::month", |instant| parts_of(instant)[1]
);
instant_part!(
    /// `time::day(instant)`: the day of the month of an instant, from 1, in UTC.
    day, "time::day", |instant| parts_of(instant)[2]
);
instant_part!(
    /// `time::hour(instant)`: the hour of the day of an instant, 0 to 23, in UTC.
    hour, "time::hour", |instant| instant.rem_euclid(MS_PER_DAY) / MS_PER_HOUR
);
instant_part!(
    /// `time::minute(instant)`: the minute of the hour of an instant, 0 to 59.
    minute, "time::minute", |instant| instant.rem_euclid(MS_PER_HOUR) / MS_PER_MINUTE
);
instant_part!(
    /// `time::second(instant)`: the second of the minute of an instant, 0 to 59.
    second, "time::second", |instant| instant.rem_euclid(MS_PER_MINUTE) / MS_PER_SECOND
);
instant_part!(
    /// `time::millisecond(instant)`: the millisecond of the second of an instant, 0 to 999.
    millisecond, "time::millisecond", |instant| instant.rem_euclid(MS_PER_SECOND)
);
instant_part!(
    /// `time::weekday(instant)`: the ISO day of the week of an instant, 1 for Monday to 7 for
    /// Sunday, in UTC.
    weekday, "time::weekday", weekday_of
);
instant_part!(
    /// `time::yearday(instant)`: the day of the year of an instant, from 1 for January 1st, in
    /// UTC.
    yearday, "time::yearday", yearday_of
);
instant_part!(
    /// `time::date_of(instant)`: the instant at midnight of the same day, in UTC.
    date_of, "time::date_of", |instant| instant - instant.rem_euclid(MS_PER_DAY)
);
instant_part!(
    /// `time::time_of(instant)`: the time of day of an instant, in milliseconds since
    /// midnight, in UTC.
    time_of, "time::time_of", |instant| instant.rem_euclid(MS_PER_DAY)
);

/// `time::to_parts(instant)`: the parts of an instant in UTC, as the dictionary
/// [`from_parts`] takes: `{"year": ..., "month": ..., "day": ..., "hour": ..., "minute": ...,
/// "second": ..., "millisecond": ...}`.
///
/// # Errors
///
/// Fails when the argument is not an int, and when allocations are forbidden.
pub fn to_parts(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    let parts = parts_of(single_int("time::to_parts", arguments)?);
    let mut entries = formula.try_map(PARTS.len())?;
    for ((name, _), part) in PARTS.iter().zip(parts) {
        entries.insert(Key(Value::String((*name).into())), Value::Int(part));
    }
    Ok(Value::dict(entries.into()))
}

/// Moves `instant` by `months` months, keeping its time of day. The day is clamped to the
/// end of the new month: one month after January 31st is the last day of February.
fn shift_months(function: &str, instant_ms: i64, months: i64) -> Result<Value> {
    let [year, month, day, hour, minute, second, millisecond] = parts_of(instant_ms);
    let total = (year as i128 * 12 + month as i128 - 1) + months as i128;
    let Ok(year) = i64::try_from(total.div_euclid(12)) else {
        bail!(ArithmeticError::Overflow, "{function}: the year is too far from 1970 for an instant");
    };
    let month = total.rem_euclid(12) as i64 + 1;
    let day = day.min(days_in_month(year, month));
    instant(function, [year, month, day, hour, minute, second, millisecond])
}

/// `time::add_months(instant, months)`: the instant `months` months later, or earlier for a
/// negative count, at the same time of day in UTC. The day is clamped to the end of the
/// month: `time::add_months(time::date(2026, 1, 31), 1)` is February 28th.
///
/// # Errors
///
/// Fails unless given two ints, and for an instant too far from 1970.
pub fn add_months(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("time::add_months", arguments, 2)?;
    shift_months("time::add_months", arguments[0].to_i64()?, arguments[1].to_i64()?)
}

/// `time::add_years(instant, years)`: the instant `years` years later, or earlier for a
/// negative count, at the same time of day in UTC. February 29th becomes February 28th in a
/// common year.
///
/// # Errors
///
/// Fails unless given two ints, and for an instant too far from 1970.
pub fn add_years(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("time::add_years", arguments, 2)?;
    let years = arguments[1].to_i64()?;
    let Some(months) = years.checked_mul(12) else {
        bail!(ArithmeticError::Overflow, "time::add_years: the year is too far from 1970 for an instant");
    };
    shift_months("time::add_years", arguments[0].to_i64()?, months)
}

/// `time::days_in_month(year, month)`: the number of days in that month, 28 to 31.
///
/// # Errors
///
/// Fails unless given two ints, and for a month outside 1 to 12.
pub fn days_in_month_of(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("time::days_in_month", arguments, 2)?;
    let year = arguments[0].to_i64()?;
    let month = check_part("time::days_in_month", "month", arguments[1].to_i64()?, 1, 12)?;
    Ok(Value::Int(days_in_month(year, month)))
}

/// `time::is_leap_year(year)`: whether the year has a February 29th, in the proleptic
/// Gregorian calendar.
pub fn is_leap_year_of(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    Ok(Value::Bool(is_leap_year(single_int("time::is_leap_year", arguments)?)))
}

const WEEKDAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const MONTHS: [&str; 12] = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
];

/// `time::fmtdt(instant, format)`: the instant as text, in UTC, following `format`. Text is
/// copied as is, except for these directives:
///
/// | Directive | Gives | Example |
/// | --- | --- | --- |
/// | `%Y` | year, at least 4 digits | `2026` |
/// | `%y` | year in the century, 2 digits | `26` |
/// | `%m` | month, 2 digits | `12` |
/// | `%d` | day of the month, 2 digits | `24` |
/// | `%H` | hour, 2 digits, 00 to 23 | `18` |
/// | `%I` | hour, 2 digits, 01 to 12 | `06` |
/// | `%p` | `AM` or `PM` | `PM` |
/// | `%M` | minute, 2 digits | `30` |
/// | `%S` | second, 2 digits | `05` |
/// | `%L` | millisecond, 3 digits | `250` |
/// | `%j` | day of the year, 3 digits | `358` |
/// | `%u` | ISO weekday, 1 for Monday to 7 for Sunday | `4` |
/// | `%a`, `%A` | weekday name, short and full | `Thu`, `Thursday` |
/// | `%b`, `%B` | month name, short and full | `Dec`, `December` |
/// | `%F` | `%Y-%m-%d` | `2026-12-24` |
/// | `%T` | `%H:%M:%S` | `18:30:05` |
/// | `%%` | `%` | `%` |
///
/// # Errors
///
/// Fails unless given an int and a string, for an unknown directive or a `%` ending the
/// format, and when allocations are forbidden.
pub fn fmtdt(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    use std::fmt::Write;
    expect_arity("time::fmtdt", arguments, 2)?;
    let instant = arguments[0].to_i64()?;
    let Value::String(format) = &arguments[1] else {
        bail!(Type, "time::fmtdt requires a format string, got {}", arguments[1].diagnostic());
    };
    let [year, month, day, hour, minute, second, millisecond] = parts_of(instant);
    // A directive is 2 characters and writes at most 24 ("%F" of a 20-digit year).
    let mut output = formula.try_string(format.len().saturating_mul(12))?;
    let mut characters = format.chars();
    while let Some(character) = characters.next() {
        if character != '%' {
            output.push(character);
            continue;
        }
        let written = match characters.next() {
            Some('Y') => write!(output, "{year:04}"),
            Some('y') => write!(output, "{:02}", year.rem_euclid(100)),
            Some('m') => write!(output, "{month:02}"),
            Some('d') => write!(output, "{day:02}"),
            Some('H') => write!(output, "{hour:02}"),
            Some('I') => write!(output, "{:02}", (hour + 11) % 12 + 1),
            Some('p') => output.write_str(if hour < 12 { "AM" } else { "PM" }),
            Some('M') => write!(output, "{minute:02}"),
            Some('S') => write!(output, "{second:02}"),
            Some('L') => write!(output, "{millisecond:03}"),
            Some('j') => write!(output, "{:03}", yearday_of(instant)),
            Some('u') => write!(output, "{}", weekday_of(instant)),
            Some('a') => output.write_str(&WEEKDAYS[weekday_of(instant) as usize - 1][..3]),
            Some('A') => output.write_str(WEEKDAYS[weekday_of(instant) as usize - 1]),
            Some('b') => output.write_str(&MONTHS[month as usize - 1][..3]),
            Some('B') => output.write_str(MONTHS[month as usize - 1]),
            Some('F') => write!(output, "{year:04}-{month:02}-{day:02}"),
            Some('T') => write!(output, "{hour:02}:{minute:02}:{second:02}"),
            Some('%') => output.write_str("%"),
            Some(other) => bail!(InvalidArgument, "time::fmtdt: unknown directive `%{other}`"),
            None => bail!(InvalidArgument, "time::fmtdt: the format ends with a lone `%`"),
        };
        written.expect("writing to a String cannot fail");
    }
    Ok(Value::String(output.into()))
}

pub fn now(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("time::now", arguments, 0)?;
    let instant = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system time before UNIX EPOCH")
        .as_millis() as i64;
    Ok(Value::Int(instant))
}

pub fn parse(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("time::parse", arguments, 2)?;
    let Value::String(input) = &arguments[0] else {
        bail!(Type, "time::parse requires a string as the first argument, got {}", arguments[0].diagnostic());
    };
    let Value::String(format) = &arguments[1] else {
        bail!(Type, "time::parse requires a string as the second argument, got {}", arguments[1].diagnostic());
    };
    // Keep the cursor and fields on the stack; successful parsing needs no allocation.
    struct Parser<'a> {
        input: &'a [u8],
        parts: [Option<i64>; 7],
        yearday: Option<i64>,
        weekday: Option<i64>,
        hour12: Option<i64>,
        pm: Option<i64>,
        short_year: Option<i64>,
    }

    fn set(slot: &mut Option<i64>, value: i64) -> Result<()> {
        if slot.is_some_and(|previous| previous != value) {
            bail!(InvalidArgument, "time::parse: conflicting fields");
        }
        *slot = Some(value);
        Ok(())
    }

    impl Parser<'_> {
        fn literal(&mut self, literal: &[u8]) -> Result<()> {
            let Some(rest) = self.input.strip_prefix(literal) else {
                bail!(InvalidArgument, "time::parse: input does not match the format");
            };
            self.input = rest;
            Ok(())
        }

        fn number(&mut self, width: usize) -> Result<i64> {
            let Some(digits) = self.input.get(..width) else {
                bail!(InvalidArgument, "time::parse: missing digits");
            };
            let mut value = 0i64;
            for &digit in digits {
                if !digit.is_ascii_digit() {
                    bail!(InvalidArgument, "time::parse: expected digits");
                }
                let Some(next) = value.checked_mul(10).and_then(|n| n.checked_add((digit - b'0') as i64)) else {
                    bail!(InvalidArgument, "time::parse: number is too large");
                };
                value = next;
            }
            self.input = &self.input[width..];
            Ok(value)
        }

        fn name(&mut self, names: &[&str], short: bool) -> Result<i64> {
            for (index, name) in names.iter().enumerate() {
                let bytes = name.as_bytes();
                let bytes = if short { &bytes[..3] } else { bytes };
                if let Some(rest) = self.input.strip_prefix(bytes) {
                    self.input = rest;
                    return Ok(index as i64 + 1);
                }
            }
            bail!(InvalidArgument, "time::parse: expected a calendar name");
        }

        fn format(&mut self, format: &[u8]) -> Result<()> {
            let mut cursor = 0;
            while cursor < format.len() {
                if format[cursor] != b'%' {
                    self.literal(&format[cursor..cursor + 1])?;
                    cursor += 1;
                    continue;
                }
                let Some(&directive) = format.get(cursor + 1) else {
                    bail!(InvalidArgument, "time::parse: the format ends with a lone `%`");
                };
                cursor += 2;
                match directive {
                    b'Y' => {
                        let negative = self.input.first() == Some(&b'-');
                        if negative || self.input.first() == Some(&b'+') {
                            self.input = &self.input[1..];
                        }
                        // Adjacent numeric fields use the formatter's minimum year width.
                        let adjacent = format.get(cursor).is_some_and(u8::is_ascii_digit)
                            || (format.get(cursor) == Some(&b'%')
                                && format.get(cursor + 1).is_some_and(|d| b"YymdHIMSLju".contains(d)));
                        let minimum = if negative { 3 } else { 4 };
                        let width = if adjacent { minimum } else {
                            self.input.iter().take_while(|b| b.is_ascii_digit()).count()
                        };
                        if width < minimum {
                            bail!(InvalidArgument, "time::parse: year has too few digits");
                        }
                        let year = self.number(width)?;
                        set(&mut self.parts[0], if negative { -year } else { year })?;
                    }
                    b'y' => {
                        let value = self.number(2)?;
                        set(&mut self.short_year, value)?;
                    }
                    b'm' | b'd' | b'H' | b'M' | b'S' | b'L' => {
                        let index = match directive {
                            b'm' => 1, b'd' => 2, b'H' => 3,
                            b'M' => 4, b'S' => 5, _ => 6,
                        };
                        let value = self.number(if directive == b'L' { 3 } else { 2 })?;
                        set(&mut self.parts[index], value)?;
                    }
                    b'I' => {
                        let value = self.number(2)?;
                        check_part("time::parse", "12-hour hour", value, 1, 12)?;
                        set(&mut self.hour12, value)?;
                    }
                    b'p' => {
                        let value = if self.input.starts_with(b"AM") { 0 } else { 1 };
                        self.literal(if value == 0 { b"AM" } else { b"PM" })?;
                        set(&mut self.pm, value)?;
                    }
                    b'j' => {
                        let value = self.number(3)?;
                        set(&mut self.yearday, value)?;
                    }
                    b'u' => {
                        let value = self.number(1)?;
                        check_part("time::parse", "weekday", value, 1, 7)?;
                        set(&mut self.weekday, value)?;
                    }
                    b'a' | b'A' => {
                        let value = self.name(&WEEKDAYS, directive == b'a')?;
                        set(&mut self.weekday, value)?;
                    }
                    b'b' | b'B' => {
                        let value = self.name(&MONTHS, directive == b'b')?;
                        set(&mut self.parts[1], value)?;
                    }
                    b'F' => self.format(b"%Y-%m-%d")?,
                    b'T' => self.format(b"%H:%M:%S")?,
                    b'%' => self.literal(b"%")?,
                    _ => bail!(InvalidArgument, "time::parse: unknown directive `%{}`", directive as char),
                }
            }
            Ok(())
        }
    }

    let mut parser = Parser {
        input: input.as_bytes(), parts: [None; 7], yearday: None,
        weekday: None, hour12: None, pm: None, short_year: None,
    };
    parser.format(format.as_bytes())?;
    if !parser.input.is_empty() {
        bail!(InvalidArgument, "time::parse: trailing input");
    }
    if let Some(short_year) = parser.short_year {
        if let Some(year) = parser.parts[0] {
            if year.rem_euclid(100) != short_year {
                bail!(InvalidArgument, "time::parse: conflicting years");
            }
        } else {
            // Conventional strptime pivot: 00..68 are 2000..2068, 69..99 are 1969..1999.
            parser.parts[0] = Some(short_year + if short_year <= 68 { 2000 } else { 1900 });
        }
    }
    if let Some(hour) = parser.hour12 {
        set(&mut parser.parts[3], hour % 12 + parser.pm.unwrap_or(0) * 12)?;
    } else if let Some(pm) = parser.pm {
        if parser.parts[3].is_none_or(|hour| hour / 12 != pm) {
            bail!(InvalidArgument, "time::parse: AM/PM requires a matching hour");
        }
    }
    if let Some(ordinal) = parser.yearday {
        let year = parser.parts[0].unwrap_or(1970);
        check_part("time::parse", "day of year", ordinal, 1, if is_leap_year(year) { 366 } else { 365 })?;
        let mut month = 1;
        let mut day = ordinal;
        while day > days_in_month(year, month) {
            day -= days_in_month(year, month);
            month += 1;
        }
        set(&mut parser.parts[1], month)?;
        set(&mut parser.parts[2], day)?;
    }
    let parts = std::array::from_fn(|i| parser.parts[i].unwrap_or(PARTS[i].1));
    let result = instant("time::parse", parts)?;
    if let (Some(weekday), Value::Int(value)) = (parser.weekday, &result) {
        if weekday_of(*value) != weekday {
            bail!(InvalidArgument, "time::parse: weekday does not match the date");
        }
    }
    Ok(result)
}

#[cfg(test)]
mod parse_tests {
    use super::*;

    #[test]
    fn formatted_dates_round_trip_and_reject_invalid_input() {
        let mut engine = Engine::new(Some(1));
        let env = Env::new();
        for value in [0, -1, i64::MIN, i64::MAX, 1_704_067_200_123] {
            for format in ["%F %T.%L", "%Y %j %I:%M:%S.%L %p %A %B %u %y %%", "%Y年%m月%d日 %H:%M:%S.%L"] {
                let format = Value::String(format.into());
                let text = fmtdt(&[Value::Int(value), format.clone()], &mut engine, &env).unwrap();
                assert_eq!(parse(&[text, format], &mut engine, &env).unwrap(), Value::Int(value));
            }
        }
        for (input, format, expected) in [
            ("20240229", "%Y%m%d", 1_709_164_800_000),
            ("12:00 AM", "%I:%M %p", 0),
            ("12:00 PM", "%I:%M %p", 43_200_000),
            ("69-01-01", "%y-%m-%d", -31_536_000_000),
            ("", "", 0),
        ] {
            let args = [Value::String(input.into()), Value::String(format.into())];
            assert_eq!(parse(&args, &mut engine, &env).unwrap(), Value::Int(expected));
        }
        for (input, format) in [
            ("2023-02-29", "%F"), ("2024-367", "%Y-%j"),
            ("24:00:00", "%T"), ("00 AM", "%I %p"),
            ("1970-01-01 Friday", "%F %A"), ("1970-01-01x", "%F"),
            ("1970/01/01", "%F"), ("1970-01", "%F"),
            ("01 02", "%m %m"), ("", "%"), ("", "%Q"),
            ("999999999999999999999999", "%Y"), ("é", "%m"),
        ] {
            let args = [Value::String(input.into()), Value::String(format.into())];
            assert!(parse(&args, &mut engine, &env).is_err(), "{input:?} {format:?}");
        }
    }
}
