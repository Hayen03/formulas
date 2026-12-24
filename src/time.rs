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
