use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use crate::env::BindingPattern;
use crate::err::{Error, LexError, Result, SyntaxError};
use crate::expr::{Comprehension, Expr, Index};
use crate::func::UserFunction;
use crate::utils::{fmt_call, fmt_parts, fully_wrapped_formula, is_word, quoted_formula_literal_end, strip_formula_dollars};
use crate::values::{Type, Value};

/// The prefix operators of the formula language.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Copy)]
pub enum UnaryOperator {
    /// `+x`: requires a number and returns it unchanged.
    Positive,
    /// `-x`: arithmetic negation, checked for integer overflow.
    Negative,
    /// `not x` or `!x`: the opposite of the operand's truthiness, always a boolean.
    Not,
    /// `~x`: flips every bit of an integer.
    BitwiseNot,
}

impl UnaryOperator {
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Positive => "+",
            Self::Negative => "-",
            Self::Not => "!",
            Self::BitwiseNot => "~",
        }
    }
}

/// The infix operators of the formula language.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Copy)]
pub enum BinaryOperator {
    /// `+`, see [`Value::try_add`].
    Add,
    /// `-`, see [`Value::try_sub`].
    Subtract,
    /// `*`, see [`Value::try_mul`].
    Multiply,
    /// `/`, always a float; see [`Value::try_div`].
    Divide,
    /// `//`, rounded towards negative infinity; see [`Value::try_floor_div`].
    FloorDivide,
    /// `%`, see [`Value::try_mod`].
    Modulo,
    /// `**`, right-associative (`2 ** 3 ** 2 == 2 ** 9`).
    Power,
    /// `==`, numeric across `int`, `float` and `bool`.
    Equal,
    /// `!=`, the negation of `==`.
    NotEqual,
    /// `<`. Comparing values without a common ordering is a type error.
    Less,
    /// `<=`.
    LessEqual,
    /// `>`.
    Greater,
    /// `>=`.
    GreaterEqual,
    /// `x in container`: an element of a list (by `==`), a substring of a string, or a key of a
    /// dictionary.
    In,
    /// `not in`, the negation of `in`.
    NotIn,
    /// `&` on integers.
    BitAnd,
    /// `^` on integers.
    BitXor,
    /// `|` on integers.
    BitOr,
    /// `and` / `&&`: short-circuits and returns one of its operands, the left one when it is
    /// falsy, else the right one.
    And,
    /// `or` / `||`: short-circuits and returns the left operand when it is truthy, else the
    /// right one.
    Or,
    /// `<<` on integers. The shift must be non-negative; bits shifted past the top are lost.
    LeftShift,
    /// `>>` on integers: arithmetic shift, which keeps the sign.
    RightShift,
    /// `>>>` on integers: logical shift, which fills with zeros as if the value were unsigned.
    LogicRightShift,
    /// `xor`: logical exclusive or of the operands' truthiness, always a boolean.
    Xor,
    /// `a ?? b`: `a`, or `b` when `a` is `null`. Short-circuits, and keeps falsy values such
    /// as `0` and `""`, which `or` replaces.
    Coalesce,
    /// `===`: equal *and* of the same type, so `1 === 1.0` is false. See [`Value::strict_eq`].
    StrictEqual,
    /// `!==`, the negation of `===`.
    StrictNotEqual,
}

impl BinaryOperator {
    /// Returns the operator as written in source, for serialization and error context.
    /// Total, since diagnostics must never panic.
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Subtract => "-",
            Self::Multiply => "*",
            Self::Divide => "/",
            Self::FloorDivide => "//",
            Self::Modulo => "%",
            Self::Power => "**",
            Self::Equal => "==",
            Self::NotEqual => "!=",
            Self::Less => "<",
            Self::LessEqual => "<=",
            Self::Greater => ">",
            Self::GreaterEqual => ">=",
            Self::In => "in",
            Self::NotIn => "not in",
            Self::BitAnd => "&",
            Self::BitXor => "^",
            Self::BitOr => "|",
            Self::And => "&&",
            Self::Or => "||",
            Self::Xor => "xor",
            Self::Coalesce => "??",
            Self::LeftShift => "<<",
            Self::RightShift => ">>",
            Self::LogicRightShift => ">>>",
            Self::StrictEqual => "===",
            Self::StrictNotEqual => "!==",
        }
    }
}

/// One lexical token, produced by [`Tokenizer`].
#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    /// An integer literal, decimal or with a `0x`, `0o` or `0b` prefix.
    Int(i64),
    /// A float literal: digits, a dot and more digits, as in `1.5`. Both sides of the dot
    /// are required, and there is no exponent form.
    Float(f64),
    /// A string literal with its escapes already processed.
    String(String),
    /// A character literal, `c'a'`.
    Char(char),
    /// A name or keyword (`let`, `fn`, `if`, `in`, ...); the parser tells them apart.
    Identifier(String),
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    FloorSlash,
    Percent,
    Ampersand,
    AndAnd,
    Caret,
    Pipe,
    OrOr,
    Equal,
    EqualEqual,
    EqualEqualEqual,
    BangEqual,
    BangEqualEqual,
    Bang,
    QuestionQuestion,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    LeftParen,
    RightParen,
    LeftBracket,
    RightBracket,
    LeftBrace,
    RightBrace,
    Comma,
    Colon,
    /// `::`, between the segments of a path (`time::date`), or two slice separators directly
    /// inside brackets (`xs[::2]`).
    PathSep,
    Dot,
    Arrow,
    /// End of the input. Always the last token.
    End,
    Tilde,
    LeftShift,
    RightShift,
    LogicRightShift,
    /// A lone `_`.
    Joker,
}

/// Writes the token as it appears in source, for syntax error messages.
impl std::fmt::Display for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Token::Int(i) => write!(f, "{i}"),
            Token::Float(flt) => write!(f, "{flt}"),
            Token::String(s) => write!(f, "{s}"),
            Token::Char(c) => write!(f, "c{c:?}"),
            Token::Identifier(ident) => write!(f, "{ident}"),
            Token::Plus => write!(f, "+"),
            Token::Minus => write!(f, "-"),
            Token::Star => write!(f, "*"),
            Token::StarStar => write!(f, "**"),
            Token::Slash => write!(f, "/"),
            Token::FloorSlash => write!(f, "//"),
            Token::Percent => write!(f, "%"),
            Token::Ampersand => write!(f, "&"),
            Token::AndAnd => write!(f, "&&"),
            Token::Caret => write!(f, "^"),
            Token::Pipe => write!(f, "|"),
            Token::OrOr => write!(f, "||"),
            Token::Equal => write!(f, "="),
            Token::EqualEqual => write!(f, "=="),
            Token::EqualEqualEqual => write!(f, "==="),
            Token::BangEqual => write!(f, "!="),
            Token::BangEqualEqual => write!(f, "!=="),
            Token::Bang => write!(f, "!"),
            Token::QuestionQuestion => write!(f, "??"),
            Token::Less => write!(f, "<"),
            Token::LessEqual => write!(f, "<="),
            Token::Greater => write!(f, ">"),
            Token::GreaterEqual => write!(f, ">="),
            Token::LeftParen => write!(f, "("),
            Token::RightParen => write!(f, ")"),
            Token::LeftBracket => write!(f, "["),
            Token::RightBracket => write!(f, "]"),
            Token::LeftBrace => write!(f, "{{"),
            Token::RightBrace => write!(f, "}}"),
            Token::Comma => write!(f, ","),
            Token::Colon => write!(f, ":"),
            Token::PathSep => write!(f, "::"),
            Token::Dot => write!(f, "."),
            Token::Arrow => write!(f, "->"),
            Token::End => write!(f, "<end>"),
            Token::Tilde => write!(f, "~"),
            Token::LeftShift => write!(f, "<<"),
            Token::RightShift => write!(f, ">>"),
            Token::LogicRightShift => write!(f, ">>>"),
            Token::Joker => write!(f, "_"),
        }
    }
}

/// Splits formula source into [`Token`]s.
///
/// ```
/// # use formulas::{Parser, Tokenizer};
/// let tokens = Tokenizer::new("1 + 2").tokenize()?;
/// let expr = Parser::new(tokens).parse()?;
/// assert_eq!(expr.to_string(), "(1) + (2)"); // `Display` parenthesizes operands
/// # Ok::<(), formulas::Error>(())
/// ```
pub struct Tokenizer {
    /// The source split into characters, so positions are character offsets.
    chars: Vec<char>,
    /// Offset of the next character to read.
    position: usize,
    /// Tokens produced and waiting to be returned. Dice notation needs it: `2d6` is
    /// returned as the tokens of `dice(2, 6)`, one at a time.
    pending: VecDeque<Token>,
}

impl Tokenizer {
    /// Creates a tokenizer over `source` at character offset zero.
    pub fn new(source: &str) -> Self {
        Self {
            chars: source.chars().collect(),
            position: 0,
            pending: VecDeque::new(),
        }
    }

    /// Tokenizes the whole source. The last token is [`Token::End`].
    ///
    /// # Errors
    ///
    /// [`Error::Lexical`] at the first character that starts no valid token.
    pub fn tokenize(mut self) -> Result<Vec<Token>> {
        let mut tokens = Vec::new();
        loop {
            let token = self.next_token()?;
            let is_end = token == Token::End;
            tokens.push(token);
            if is_end {
                break;
            }
        }
        Ok(tokens)
    }

    /// Scans and returns the next token from the formula source.
    fn next_token(&mut self) -> Result<Token> {
        if let Some(token) = self.pending.pop_front() {
            return Ok(token);
        }
        while self
            .chars
            .get(self.position)
            .is_some_and(|character| character.is_whitespace())
        {
            self.position += 1;
        }
        let Some(character) = self.chars.get(self.position).copied() else {
            return Ok(Token::End);
        };

        if character == '#' {
            let start = self.position;
            self.position += 1;
            return self.radix_integer(16, start);
        }
        if character.is_ascii_digit() {
            return self.number_or_dice();
        }
        if character == '\'' || character == '"' {
            return self.string(character);
        }
        if character == 'c' && let Some(quote @ ('\'' | '"')) = self.chars.get(self.position + 1).copied() {
            return self.character(quote);
        }
        if character == '$' {
            if self
                .chars
                .get(self.position + 1)
                .is_some_and(|character| is_word(*character))
            {
                self.position += 1;
                return self.identifier();
            }
            return Err(Error::Lexical { position: self.position, kind: LexError::UnexpectedCharacter('$') });
        }
        if character == '_' || character.is_alphabetic() {
            return self.identifier();
        }

        self.position += 1;
        Ok(match character {
            '+' => Token::Plus,
            '-' => {
                if self.chars.get(self.position) == Some(&'>') {
                    self.position += 1;
                    Token::Arrow
                } else {
                    Token::Minus
                }
            }
            '*' => {
                if self.chars.get(self.position) == Some(&'*') {
                    self.position += 1;
                    Token::StarStar
                } else {
                    Token::Star
                }
            },
            '%' => Token::Percent,
            '&' => {
                if self.chars.get(self.position) == Some(&'&') {
                    self.position += 1;
                    Token::AndAnd
                } else {
                    Token::Ampersand
                }
            }
            '^' => Token::Caret,
            '|' => {
                if self.chars.get(self.position) == Some(&'|') {
                    self.position += 1;
                    Token::OrOr
                } else {
                    Token::Pipe
                }
            }
            '(' => Token::LeftParen,
            ')' => Token::RightParen,
            '[' => Token::LeftBracket,
            ']' => Token::RightBracket,
            '{' => Token::LeftBrace,
            '}' => Token::RightBrace,
            ',' => Token::Comma,
            ':' => {
                if self.chars.get(self.position) == Some(&':') {
                    self.position += 1;
                    Token::PathSep
                } else {
                    Token::Colon
                }
            }
            '.' => Token::Dot,
            '~' => Token::Tilde,
            '?' => {
                if self.chars.get(self.position) == Some(&'?') {
                    self.position += 1;
                    Token::QuestionQuestion
                } else {
                    return Err(Error::Lexical { position: self.position - 1, kind: LexError::LoneQuestionMark });
                }
            }
            '/' => {
                if self.chars.get(self.position) == Some(&'/') {
                    self.position += 1;
                    Token::FloorSlash
                } else {
                    Token::Slash
                }
            }
            '=' => {
                if self.chars.get(self.position) == Some(&'=') {
                    self.position += 1;
                    if self.chars.get(self.position) == Some(&'=') {
                        self.position += 1;
                        Token::EqualEqualEqual
                    } else {
                        Token::EqualEqual
                    }
                } else {
                    Token::Equal
                }
            }
            '!' => {
                if self.chars.get(self.position) == Some(&'=') {
                    self.position += 1;
                    if self.chars.get(self.position) == Some(&'=') {
                        self.position += 1;
                        Token::BangEqualEqual
                    } else {
                        Token::BangEqual
                    }
                } else {
                    Token::Bang
                }
            }
            '<' => {
                let n = self.chars.get(self.position);
                if n == Some(&'=') {
                    self.position += 1;
                    Token::LessEqual
                } else if n == Some(&'<') {
                    self.position += 1;
                    Token::LeftShift
                } else {
                    Token::Less
                }
            }
            '>' => {
                let n = self.chars.get(self.position);
                if n == Some(&'=') {
                    self.position += 1;
                    Token::GreaterEqual
                } else if n == Some(&'>') {
                    self.position += 1;
                    let m = self.chars.get(self.position);
                    if m == Some(&'>') {
                        self.position += 1;
                        Token::LogicRightShift
                    } else {
                        Token::RightShift
                    }
                } else {
                    Token::Greater
                }
            }
            _ => return Err(Error::Lexical { position: self.position - 1, kind: LexError::UnexpectedCharacter(character) }),
        })
    }

    /// Reads the digits after a radix prefix, with the same checks for `#` and `0x`.
    fn radix_integer(&mut self, radix: u32, literal_start: usize) -> Result<Token> {
        let digits_start = self.position;
        while self
            .chars
            .get(self.position)
            .is_some_and(|character| character.is_digit(radix))
        {
            self.position += 1;
        }
        if self.position == digits_start {
            return Err(Error::Lexical { position: self.position, kind: LexError::MissingDigits { radix } });
        }
        if self
            .chars
            .get(self.position)
            .is_some_and(|character| character.is_ascii_alphanumeric() || *character == '_')
        {
            return Err(Error::Lexical { position: self.position, kind: LexError::InvalidDigit { radix } });
        }
        let digits: String = self.chars[digits_start..self.position].iter().collect();
        let value = i64::from_str_radix(&digits, radix).map_err(|source| {
            let literal: String = self.chars[literal_start..self.position].iter().collect();
            Error::Lexical { position: literal_start, kind: LexError::InvalidInteger { literal, source } }
        })?;
        Ok(Token::Int(value))
    }

    /// Tokenizes an integer, float, radix-prefixed integer, or dice notation.
    fn number_or_dice(&mut self) -> Result<Token> {
        let start = self.position;

        if self.chars.get(start) == Some(&'0') {
            if let Some(prefix) = self.chars.get(start + 1).copied() {
                let radix = match prefix {
                    'x' | 'X' => Some(16),
                    'b' | 'B' => Some(2),
                    'o' | 'O' => Some(8),
                    _ => None,
                };
                if let Some(radix) = radix {
                    self.position += 2;
                    return self.radix_integer(radix, start);
                }
            }
        }

        while self
            .chars
            .get(self.position)
            .is_some_and(|character| character.is_ascii_digit())
        {
            self.position += 1;
        }

        let integer_text: String = self.chars[start..self.position].iter().collect();
        if self.chars.get(self.position) == Some(&'d')
            && self
                .chars
                .get(self.position + 1)
                .is_some_and(|character| character.is_ascii_digit())
        {
            self.position += 1;
            let sides_start = self.position;
            while self
                .chars
                .get(self.position)
                .is_some_and(|character| character.is_ascii_digit())
            {
                self.position += 1;
            }
            let sides_text: String = self.chars[sides_start..self.position].iter().collect();
            let number = Self::parse_integer(&integer_text, start)?;
            let sides = Self::parse_integer(&sides_text, sides_start)?;
            self.pending.extend([
                Token::LeftParen,
                Token::Int(number),
                Token::Comma,
                Token::Int(sides),
                Token::RightParen,
            ]);
            return Ok(Token::Identifier("dice".to_owned()));
        }

        if self.chars.get(self.position) == Some(&'.')
            && self
                .chars
                .get(self.position + 1)
                .is_some_and(|character| character.is_ascii_digit())
        {
            self.position += 1;
            while self
                .chars
                .get(self.position)
                .is_some_and(|character| character.is_ascii_digit())
            {
                self.position += 1;
            }
            let text: String = self.chars[start..self.position].iter().collect();
            return text.parse::<f64>().map(Token::Float).map_err(|source| Error::Lexical {
                position: start, kind: LexError::InvalidFloat { literal: text, source },
            });
        }

        Ok(Token::Int(Self::parse_integer(&integer_text, start)?))
    }

    /// Parses decimal digits into an `i64`, reporting `position`, the literal's start, when
    /// the literal exceeds 64 bits.
    fn parse_integer(literal: &str, position: usize) -> Result<i64> {
        literal.parse().map_err(|source| Error::Lexical {
            position, kind: LexError::InvalidInteger { literal: literal.to_owned(), source },
        })
    }

    /// Tokenizes a quoted string literal.
    fn string(&mut self, quote: char) -> Result<Token> {
        let quote_start = self.position;
        if let Some(quote_end) = quoted_formula_literal_end(&self.chars, quote_start) {
            let output = self.chars[quote_start + 1..quote_end].iter().collect();
            self.position = quote_end + 1;
            return Ok(Token::String(output));
        }

        self.position += 1;
        let mut output = String::new();
        while let Some(character) = self.chars.get(self.position).copied() {
            self.position += 1;
            if character == quote {
                return Ok(Token::String(output));
            }
            if character == '\\' {
                let escaped = self
                    .chars
                    .get(self.position)
                    .copied()
                    .ok_or_else(|| Error::Lexical { position: self.position - 1, kind: LexError::IncompleteEscape })?;
                self.position += 1;
                output.push(match escaped {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    '\\' => '\\',
                    '\'' => '\'',
                    '"' => '"',
                    'u' => {
                        let hex_digits: String = self
                            .chars
                            .get(self.position..self.position + 4)
                            .ok_or_else(|| Error::Lexical { position: self.position - 2, kind: LexError::IncompleteEscape })?
                            .iter()
                            .collect();
                        self.position += 4;
                        let code_point = u32::from_str_radix(&hex_digits, 16).map_err(|source| Error::Lexical {
                            position: self.position - 4,
                            kind: LexError::InvalidUnicodeEscape { literal: hex_digits.clone(), source: Some(source) },
                        })?;
                        char::from_u32(code_point).ok_or_else(|| Error::Lexical {
                            position: self.position - 4,
                            kind: LexError::InvalidUnicodeEscape { literal: hex_digits.clone(), source: None },
                        })?
                    },
                    other => other,
                });
            } else {
                output.push(character);
            }
        }
        Err(Error::Lexical { position: quote_start, kind: LexError::UnterminatedString })
    }

    /// Tokenizes a character literal, `c'a'`: a string literal after `c` that holds exactly one
    /// character once its escapes are read.
    fn character(&mut self, quote: char) -> Result<Token> {
        let start = self.position;
        self.position += 1;
        let Token::String(text) = self.string(quote)? else {
            unreachable!("string literals tokenize as strings")
        };
        let mut characters = text.chars();
        match (characters.next(), characters.next()) {
            (Some(character), None) => Ok(Token::Char(character)),
            _ => Err(Error::Lexical { position: start, kind: LexError::InvalidChar { literal: text } }),
        }
    }

    /// Tokenizes an identifier or reserved keyword.
    fn identifier(&mut self) -> Result<Token> {
        let start = self.position;
        while self
            .chars
            .get(self.position)
            .is_some_and(|character| is_word(*character))
        {
            self.position += 1;
        }
        if start == self.position {
            return Err(Error::Lexical { position: start, kind: LexError::ExpectedIdentifier });
        }
        let id = self.chars[start..self.position].iter().collect();
        if id == "_" {
            return Ok(Token::Joker);
        }
        Ok(Token::Identifier(
            id,
        ))
    }
}

/// Builds an [`Expr`] from tokens, by recursive descent.
pub struct Parser {
    /// Tokens read so far. With an attached tokenizer, more are read on demand.
    pub(crate) tokens: Vec<Token>,
    /// Index of the next token to consume.
    pub(crate) position: usize,
    /// Source of further tokens when parsing incrementally (see [`parse_next`](crate::parse_next));
    /// `None` when all tokens were supplied up front.
    pub(crate) tokenizer: Option<Tokenizer>,
    /// For incremental parsing: the source offset just after each token, so the caller learns
    /// where the parsed expression stopped.
    pub(crate) token_ends: Vec<usize>,
    /// A tokenizer error met while pulling tokens on demand, kept until the parser reaches it.
    pub(crate) lexical_error: Option<crate::err::Error>,
    /// Whether the parser reads an index or a slice bound directly inside `[...]`, where `::`
    /// after an operand separates slice bounds instead of path segments.
    pub(crate) in_brackets: bool,
}

impl Parser {
    /// Creates a parser positioned before the first token.
    pub fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            position: 0,
            tokenizer: None,
            token_ends: Vec::new(),
            lexical_error: None,
            in_brackets: false,
        }
    }

    /// Parses the tokens as one complete formula.
    ///
    /// # Errors
    ///
    /// [`Error::Syntax`] when the tokens do not form a formula, or tokens remain after it.
    pub fn parse(mut self) -> Result<Expr> {
        let expression = self.parse_expression()?;
        if !matches!(self.peek(), Token::End) {
            return Err(Error::Syntax {
                token_index: self.position,
                kind: SyntaxError::TrailingToken { found: self.peek().clone() },
            });
        }
        Ok(expression)
    }

    /// Parses one expression at the lowest precedence level.
    pub(crate) fn parse_expression(&mut self) -> Result<Expr> {
        self.parse_conditional()
    }

    /// Parses `fn x, y -> body`, or `fn -> body` for a function that reads its arguments
    /// through `args`.
    ///
    /// Parameter names must be distinct, and reserved words are refused.
    fn parse_function(&mut self) -> Result<Expr> {
        let mut parameters = Vec::new();
        let mut names = HashSet::new();
        if !matches!(self.peek(), Token::Arrow) {
            loop {
                parameters.push(self.parse_binding_pattern(&mut names, true, false)?);
                if !matches!(self.peek(), Token::Comma) {
                    break;
                }
                self.advance();
            }
        }
        self.expect(Token::Arrow)?;
        let body = self.parse_expression()?;
        Ok(Expr::Function(UserFunction::new(Some(parameters.into()), Arc::new(body))))
    }

    /// Parses `let x = value, y = value for body`.
    fn parse_let(&mut self) -> Result<Expr> {
        let mut bindings = Vec::new();
        let mut names = HashSet::new();
        loop {
            let pattern = self.parse_binding_pattern(&mut names, false, false)?;
            self.expect(Token::Equal)?;
            let value = self.parse_expression()?;
            bindings.push((pattern, value));
            if !matches!(self.peek(), Token::Comma) {
                break;
            }
            self.advance();
        }
        self.expect_identifier("for")?;
        let body = self.parse_expression()?;
        Ok(Expr::Let {
            bindings: bindings.into(),
            body: Arc::from(body),
        })
    }

    /// Parses a binding pattern: a name, `_`, or a list pattern with nested patterns. Rest
    /// captures (`*name`, `*_`) are accepted inside a list only.
    fn parse_binding_pattern(
        &mut self,
        names: &mut HashSet<String>,
        parameter: bool,
        allow_rest: bool,
    ) -> Result<BindingPattern> {
        let token_index = self.position;
        match self.advance().clone() {
            Token::Joker => Ok(BindingPattern::Joker),
            Token::Identifier(name) => {
                if is_reserved_binding(&name) || (parameter && name == "args") {
                    return Err(Error::Syntax { token_index, kind: SyntaxError::InvalidBinding { name } });
                }
                if !names.insert(name.clone()) {
                    return Err(Error::Syntax { token_index, kind: SyntaxError::DuplicateBinding { name } });
                }
                Ok(BindingPattern::Name(name))
            }
            Token::Star if allow_rest => {
                let token_index = self.position;
                let found = self.advance().clone();
                if found == Token::Joker {
                    return Ok(BindingPattern::RestJoker);
                }
                let Token::Identifier(rest) = found else {
                    return Err(Error::Syntax {
                        token_index,
                        kind: SyntaxError::ExpectedBinding { found },
                    });
                };
                if is_reserved_binding(&rest) || (parameter && rest == "args") {
                    return Err(Error::Syntax { token_index, kind: SyntaxError::InvalidBinding { name: rest } });
                }
                if !names.insert(rest.clone()) {
                    return Err(Error::Syntax { token_index, kind: SyntaxError::DuplicateBinding { name: rest } });
                }
                Ok(BindingPattern::Rest { rest })
            }
            Token::LeftBracket => {
                let mut items = Vec::new();
                let mut has_rest = false;
                if !matches!(self.peek(), Token::RightBracket) {
                    loop {
                        let token_index = self.position;
                        let pattern = self.parse_binding_pattern(names, parameter, true)?;
                        if (matches!(pattern, BindingPattern::Rest { .. }) || matches!(pattern, BindingPattern::RestJoker))
                            && std::mem::replace(&mut has_rest, true)
                        {
                            return Err(Error::Syntax { token_index, kind: SyntaxError::MultipleRestPatterns });
                        }
                        items.push(pattern);
                        if !self.match_token(Token::Comma)
                            || matches!(self.peek(), Token::RightBracket)
                        {
                            break;
                        }
                    }
                }
                self.expect(Token::RightBracket)?;
                Ok(BindingPattern::List(items))
            }
            found => Err(Error::Syntax { token_index, kind: SyntaxError::ExpectedBinding { found } }),
        }
    }

    /// Parses `then if condition else otherwise`, the lowest precedence level. `else` is
    /// required; the `else` branch may itself be conditional.
    fn parse_conditional(&mut self) -> Result<Expr> {
        let then_expression = self.parse_coalesce()?;
        if self.match_identifier("if") {
            let condition = self.parse_coalesce()?;
            self.expect_identifier("else")?;
            let else_expression = self.parse_expression()?;
            Ok(Expr::Ternary {
                then_expression: Arc::from(then_expression),
                condition: Arc::from(condition),
                else_expression: Arc::from(else_expression),
            })
        } else {
            Ok(then_expression)
        }
    }

    /// Parses `??`, which binds below `or` and associates to the right.
    fn parse_coalesce(&mut self) -> Result<Expr> {
        let left = self.parse_or()?;
        if self.match_token(Token::QuestionQuestion) {
            Ok(Expr::Binary(
                Arc::new(left),
                BinaryOperator::Coalesce,
                Arc::new(self.parse_coalesce()?),
            ))
        } else {
            Ok(left)
        }
    }

    /// Parses `or` and `||`, left-associative.
    fn parse_or(&mut self) -> Result<Expr> {
        let mut expression = self.parse_xor()?;
        while self.match_identifier("or") || self.match_token(Token::OrOr) {
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::Or,
                Arc::from(self.parse_xor()?),
            );
        }
        Ok(expression)
    }

    /// Parses `xor`, between `or` and `and`.
    fn parse_xor(&mut self) -> Result<Expr> {
        let mut expression = self.parse_and()?;
        while self.match_identifier("xor") {
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::Xor,
                Arc::from(self.parse_and()?),
            );
        }
        Ok(expression)
    }

    /// Parses `and` and `&&`, left-associative.
    fn parse_and(&mut self) -> Result<Expr> {
        let mut expression = self.parse_not()?;
        while self.match_identifier("and") || self.match_token(Token::AndAnd) {
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::And,
                Arc::from(self.parse_not()?),
            );
        }
        Ok(expression)
    }

    /// Parses prefix `not`, which binds below comparisons: `not a == b` is `not (a == b)`.
    fn parse_not(&mut self) -> Result<Expr> {
        if self.match_identifier("not") {
            Ok(Expr::Unary(
                UnaryOperator::Not,
                Arc::from(self.parse_not()?),
            ))
        } else {
            self.parse_comparison()
        }
    }

    /// Parses a comparison or a chain of them (`==`, `!=`, `===`, `!==`, `<`, `<=`, `>`,
    /// `>=`, `in`, `not in`). `a < b < c` becomes one [`Expr::CompareChain`].
    fn parse_comparison(&mut self) -> Result<Expr> {
        let first = self.parse_bit_or()?;
        let mut comparisons = Vec::new();
        loop {
            let is_not_in = matches!(self.peek(), Token::Identifier(value) if value == "not")
                && matches!(self.peek_n(1), Token::Identifier(next) if next == "in");
            let operator = match self.peek() {
                Token::EqualEqual => Some(BinaryOperator::Equal),
                Token::BangEqual => Some(BinaryOperator::NotEqual),
                Token::Less => Some(BinaryOperator::Less),
                Token::LessEqual => Some(BinaryOperator::LessEqual),
                Token::Greater => Some(BinaryOperator::Greater),
                Token::GreaterEqual => Some(BinaryOperator::GreaterEqual),
                Token::EqualEqualEqual => Some(BinaryOperator::StrictEqual),
                Token::BangEqualEqual => Some(BinaryOperator::StrictNotEqual),
                Token::Identifier(value) if value == "in" => Some(BinaryOperator::In),
                Token::Identifier(value) if value == "not" && is_not_in => {
                    self.advance();
                    Some(BinaryOperator::NotIn)
                }
                _ => None,
            };
            let Some(operator) = operator else {
                break;
            };
            self.advance();
            comparisons.push((operator, self.parse_bit_or()?));
        }
        if comparisons.is_empty() {
            Ok(first)
        } else {
            Ok(Expr::CompareChain(Arc::from(first), comparisons.into()))
        }
    }

    /// Parses `|`, left-associative.
    fn parse_bit_or(&mut self) -> Result<Expr> {
        let mut expression = self.parse_bit_xor()?;
        while matches!(self.peek(), Token::Pipe) {
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::BitOr,
                Arc::from(self.parse_bit_xor()?),
            );
        }
        Ok(expression)
    }

    /// Parses `^`, left-associative.
    fn parse_bit_xor(&mut self) -> Result<Expr> {
        let mut expression = self.parse_bit_and()?;
        while matches!(self.peek(), Token::Caret) {
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::BitXor,
                Arc::from(self.parse_bit_and()?),
            );
        }
        Ok(expression)
    }

    /// Parses `&`, left-associative.
    fn parse_bit_and(&mut self) -> Result<Expr> {
        let mut expression = self.parse_shift()?;
        while matches!(self.peek(), Token::Ampersand) {
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::BitAnd,
                Arc::from(self.parse_shift()?),
            );
        }
        Ok(expression)
    }

    /// Parses `<<`, `>>` and `>>>`, left-associative.
    fn parse_shift(&mut self) -> Result<Expr> {
        let mut expression = self.parse_sum()?;
        loop {
            let operator = match self.peek() {
                Token::LeftShift => Some(BinaryOperator::LeftShift),
                Token::RightShift => Some(BinaryOperator::RightShift),
                Token::LogicRightShift => Some(BinaryOperator::LogicRightShift),
                _ => None,
            };
            let Some(operator) = operator else {
                break;
            };
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                operator,
                Arc::from(self.parse_sum()?),
            );
        }
        Ok(expression)
    }

    /// Parses `+` and `-`, left-associative.
    fn parse_sum(&mut self) -> Result<Expr> {
        let mut expression = self.parse_term()?;
        loop {
            let operator = match self.peek() {
                Token::Plus => Some(BinaryOperator::Add),
                Token::Minus => Some(BinaryOperator::Subtract),
                _ => None,
            };
            let Some(operator) = operator else {
                break;
            };
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                operator,
                Arc::from(self.parse_term()?),
            );
        }
        Ok(expression)
    }

    /// Parses `*`, `/`, `//` and `%`, left-associative.
    fn parse_term(&mut self) -> Result<Expr> {
        let mut expression = self.parse_unary()?;
        loop {
            let operator = match self.peek() {
                Token::Star => Some(BinaryOperator::Multiply),
                Token::Slash => Some(BinaryOperator::Divide),
                Token::FloorSlash => Some(BinaryOperator::FloorDivide),
                Token::Percent => Some(BinaryOperator::Modulo),
                _ => None,
            };
            let Some(operator) = operator else {
                break;
            };
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                operator,
                Arc::from(self.parse_unary()?),
            );
        }
        Ok(expression)
    }

    /// Parses the prefix operators `-`, `+`, `!` and `~`.
    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Token::Bang => {
                self.advance();
                Ok(Expr::Unary(
                    UnaryOperator::Not,
                    Arc::from(self.parse_unary()?),
                ))
            }
            Token::Plus => {
                self.advance();
                Ok(Expr::Unary(
                    UnaryOperator::Positive,
                    Arc::from(self.parse_unary()?),
                ))
            }
            Token::Minus => {
                self.advance();
                Ok(Expr::Unary(
                    UnaryOperator::Negative,
                    Arc::from(self.parse_unary()?),
                ))
            }
            Token::Tilde => {
                self.advance();
                Ok(Expr::Unary(
                    UnaryOperator::BitwiseNot,
                    Arc::from(self.parse_unary()?),
                ))
            }
            _ => self.parse_power(),
        }
    }

    /// Parses `**`, which binds tighter than prefix operators on its left (`-2 ** 2` is
    /// `-(2 ** 2)`) and associates to the right.
    fn parse_power(&mut self) -> Result<Expr> {
        let mut expression = self.parse_postfix()?;
        if matches!(self.peek(), Token::StarStar) {
            self.advance();
            expression = Expr::Binary(
                Arc::from(expression),
                BinaryOperator::Power,
                Arc::from(self.parse_unary()?),
            );
        }
        Ok(expression)
    }

    /// Parses calls `f(...)`, members `.name` and `.0`, indexing `[i]` and slices
    /// `[a:b:c]`, applied left to right.
    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expression = self.parse_primary()?;
        loop {
            match self.peek() {
                Token::LeftParen => {
                    self.advance();
                    let arguments = self.with_brackets(false, |parser| {
                        let mut arguments = Vec::new();
                        if !matches!(parser.peek(), Token::RightParen) {
                            loop {
                                arguments.push(parser.parse_expression()?);
                                if matches!(parser.peek(), Token::Comma) {
                                    parser.advance();
                                } else {
                                    break;
                                }
                            }
                        }
                        parser.expect(Token::RightParen)?;
                        Ok(arguments)
                    })?;
                    expression = Expr::Call(Arc::from(expression), arguments.into());
                }
                Token::Dot => {
                    self.advance();
                    let token_index = self.position;
                    let property = match self.advance().clone() {
                        Token::Identifier(property) => Index::String(property.into()),
                        Token::Int(index) if index >= 0 => Index::Int(index),
                        found => return Err(Error::Syntax { token_index, kind: SyntaxError::ExpectedProperty { found } }),
                    };
                    expression = Expr::Get(Arc::from(expression), property);
                }
                Token::LeftBracket => {
                    self.advance();
                    expression = self.with_brackets(true, |parser| parser.parse_brackets(expression))?;
                }
                _ => break,
            }
        }
        Ok(expression)
    }

    /// Parses the inside of `object[...]` and its closing bracket: an index, or a slice
    /// `[a:b:c]`. A `::` stands for two colons, as in `[::2]` and `[1::2]`, so a path there
    /// needs parentheses: `xs[(geo::origin)]`.
    fn parse_brackets(&mut self, object: Expr) -> Result<Expr> {
        let start = if matches!(self.peek(), Token::Colon | Token::PathSep) {
            None
        } else {
            Some(Arc::new(self.parse_expression()?))
        };
        let (end, step) = if self.match_token(Token::PathSep) {
            let step = if matches!(self.peek(), Token::RightBracket) {
                None
            } else {
                Some(Arc::new(self.parse_expression()?))
            };
            (None, step)
        } else if self.match_token(Token::Colon) {
            let end = if matches!(self.peek(), Token::Colon | Token::RightBracket) {
                None
            } else {
                Some(Arc::new(self.parse_expression()?))
            };
            let step = if self.match_token(Token::Colon) && !matches!(self.peek(), Token::RightBracket) {
                Some(Arc::new(self.parse_expression()?))
            } else {
                None
            };
            (end, step)
        } else {
            self.expect(Token::RightBracket)?;
            return Ok(Expr::Index(Arc::new(object), start.expect("an index was parsed")));
        };
        self.expect(Token::RightBracket)?;
        Ok(Expr::Slice { object: Arc::new(object), start, end, step })
    }

    /// Runs `parse` with [`in_brackets`](Self::in_brackets) set to `in_brackets`, then restores
    /// it.
    fn with_brackets<T>(&mut self, in_brackets: bool, parse: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let outer = std::mem::replace(&mut self.in_brackets, in_brackets);
        let result = parse(self);
        self.in_brackets = outer;
        result
    }

    /// Parses the segments of a path after its first one, `::b::c`, and builds the path.
    /// Directly inside brackets, a `::` after the first segment separates slice bounds, so it
    /// is left unread.
    fn parse_path(&mut self, first: Arc<str>, rooted: bool) -> Result<Expr> {
        let mut path = vec![first];
        while !self.in_brackets && matches!(self.peek(), Token::PathSep) {
            self.advance();
            path.push(self.parse_path_segment()?);
        }
        Ok(Expr::Path { path: path.into(), rooted })
    }

    /// Reads one path segment: a name.
    fn parse_path_segment(&mut self) -> Result<Arc<str>> {
        let token_index = self.position;
        match self.advance().clone() {
            Token::Identifier(segment) => Ok(segment.into()),
            found => Err(Error::Syntax { token_index, kind: SyntaxError::ExpectedPathSegment { found } }),
        }
    }

    /// Parses a literal, a name, a path, a parenthesized expression, a list or dictionary
    /// (literal or comprehension), `let`, `fn` or `_`.
    fn parse_primary(&mut self) -> Result<Expr> {
        // Parentheses, lists and dictionaries end the scope of the brackets around them.
        if self.in_brackets && matches!(self.peek(), Token::LeftParen | Token::LeftBracket | Token::LeftBrace) {
            return self.with_brackets(false, Self::parse_primary);
        }
        let token_index = self.position;
        match self.advance().clone() {
            // `::a::b` and `::a`: a path from the root namespace.
            Token::PathSep => {
                let first = self.parse_path_segment()?;
                self.parse_path(first, true)
            }
            Token::Joker => Ok(Expr::Joker),
            // Recognize expression keywords wherever an operand is accepted.
            // Their bodies still consume a full expression, preserving scope.
            Token::Identifier(value) if value == "let" => self.parse_let(),
            Token::Identifier(value) if value == "fn" => self.parse_function(),
            Token::Int(value) => Ok(Expr::Literal(Value::Int(value))),
            Token::Float(value) => Ok(Expr::Literal(Value::Float(value))),
            Token::String(value) => Ok(Expr::Literal(Value::String(value.into()))),
            Token::Char(value) => Ok(Expr::Literal(Value::Char(value))),
            Token::Identifier(value) if value == "True" || value == "true" => {
                Ok(Expr::Literal(Value::Bool(true)))
            }
            Token::Identifier(value) if value == "False" || value == "false" => {
                Ok(Expr::Literal(Value::Bool(false)))
            }
            Token::Identifier(value) if value == "None" || value == "null" => {
                Ok(Expr::Literal(Value::Null))
            }
            Token::Identifier(value) if !self.in_brackets && matches!(self.peek(), Token::PathSep) => self.parse_path(value.into(), false),
            Token::Identifier(value) => Ok(match Type::from_name(&value) {
                Some(value_type) => Expr::Literal(Value::Type(value_type)),
                None => Expr::Variable(Arc::from(value)),
            }),
            Token::LeftParen => {
                let expression = self.parse_expression()?;
                self.expect(Token::RightParen)?;
                Ok(expression)
            }
            Token::LeftBracket => {
                if matches!(self.peek(), Token::RightBracket) {
                    self.advance();
                    return Ok(Expr::List(Arc::from(Vec::new())));
                }
                let first = self.parse_expression()?;
                if self.match_identifier("for") {
                    let (targets, iterable, filter) = self.parse_comprehension_clause()?;
                    self.expect(Token::RightBracket)?;
                    return Ok(Expr::ListComprehension {
                        value: Arc::from(first),
                        comprehension: Comprehension {
                            targets: targets.into(),
                            iterable: Arc::from(iterable),
                            filter: filter.map(Arc::from),
                        },
                    });
                }
                let mut values = vec![first];
                while matches!(self.peek(), Token::Comma) {
                    self.advance();
                    if matches!(self.peek(), Token::RightBracket) {
                        break;
                    }
                    values.push(self.parse_expression()?);
                }
                self.expect(Token::RightBracket)?;
                Ok(Expr::List(Arc::from(values)))
            }
            Token::LeftBrace => {
                if matches!(self.peek(), Token::RightBrace) {
                    self.advance();
                    return Ok(Expr::Dict(Vec::new().into()));
                }
                let first_key = self.parse_expression()?;
                self.expect(Token::Colon)?;
                let first_value = self.parse_expression()?;
                if self.match_identifier("for") {
                    let (targets, iterable, filter) = self.parse_comprehension_clause()?;
                    self.expect(Token::RightBrace)?;
                    return Ok(Expr::DictComprehension {
                        key: Arc::from(first_key),
                        value: Arc::from(first_value),
                        comprehension: Comprehension {
                            targets: targets.into(),
                            iterable: Arc::from(iterable),
                            filter: filter.map(Arc::from),
                        },
                    });
                }
                let mut entries = vec![(first_key, first_value)];
                while matches!(self.peek(), Token::Comma) {
                    self.advance();
                    if matches!(self.peek(), Token::RightBrace) {
                        break;
                    }
                    let key = self.parse_expression()?;
                    self.expect(Token::Colon)?;
                    let value = self.parse_expression()?;
                    entries.push((key, value));
                }
                self.expect(Token::RightBrace)?;
                Ok(Expr::Dict(Arc::from(entries)))
            }
            found => Err(Error::Syntax { token_index, kind: SyntaxError::ExpectedExpression { found } }),
        }
    }

    /// Parses the targets, iterable and optional filter of a comprehension:
    /// `for targets in iterable if filter`.
    fn parse_comprehension_clause(&mut self) -> Result<(Vec<BindingPattern>, Expr, Option<Expr>)> {
        let mut targets = Vec::new();
        let mut names = HashSet::new();
        let mut has_rest = false;
        let start = self.position;
        loop {
            let token_index = self.position;
            let target = self.parse_binding_pattern(&mut names, false, true)?;
            if matches!(target, BindingPattern::Rest { .. } | BindingPattern::RestJoker)
                && std::mem::replace(&mut has_rest, true)
            {
                return Err(Error::Syntax { token_index, kind: SyntaxError::MultipleRestPatterns });
            }
            targets.push(target);
            if !matches!(self.peek(), Token::Comma) {
                break;
            }
            self.advance();
        }
        if targets.len() == 1 && has_rest {
            return Err(Error::Syntax {
                token_index: start,
                kind: SyntaxError::ExpectedBinding { found: Token::Star },
            });
        }
        self.expect_identifier("in")?;
        let iterable = self.parse_coalesce()?;
        let filter = if self.match_identifier("if") {
            Some(self.parse_coalesce()?)
        } else {
            None
        };
        Ok((targets, iterable, filter))
    }

    /// Returns the current token without consuming it.
    fn peek(&mut self) -> &Token {
        self.peek_n(0)
    }

    /// Returns the token `offset` places ahead without consuming it.
    fn peek_n(&mut self, offset: usize) -> &Token {
        self.fill_tokens(self.position + offset);
        self.tokens
            .get(self.position + offset)
            .unwrap_or(&Token::End)
    }

    /// Reads tokens up to `position` from the attached tokenizer, recording where each
    /// ends.
    fn fill_tokens(&mut self, position: usize) {
        while self.tokens.len() <= position {
            let Some(tokenizer) = self.tokenizer.as_mut() else {
                break;
            };
            let token = match tokenizer.next_token() {
                Ok(token) => token,
                Err(error) => {
                    // A lexical error only matters if the grammar requires this
                    // token. At an expression boundary it belongs to the suffix.
                    self.lexical_error = Some(error);
                    Token::End
                }
            };
            let is_end = token == Token::End;
            self.token_ends.push(tokenizer.position);
            self.tokens.push(token);
            if is_end {
                self.tokenizer = None;
            }
        }
    }

    /// Consumes and returns the current token.
    fn advance(&mut self) -> &Token {
        let position = self.position;
        self.fill_tokens(position);
        if self.position < self.tokens.len() {
            self.position += 1;
        }
        self.tokens.get(position).unwrap_or(&Token::End)
    }

    /// Consumes the current token when it is the identifier `expected`.
    fn match_identifier(&mut self, expected: &str) -> bool {
        if matches!(self.peek(), Token::Identifier(value) if value == expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consumes the current token when it equals `expected`.
    fn match_token(&mut self, expected: Token) -> bool {
        if self.peek() == &expected {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consumes the identifier `expected`, or fails with a syntax error.
    fn expect_identifier(&mut self, expected: &str) -> Result<()> {
        if self.match_identifier(expected) {
            Ok(())
        } else {
            Err(Error::Syntax {
                token_index: self.position,
                kind: SyntaxError::ExpectedKeyword { expected: expected.to_owned(), found: self.peek().clone() },
            })
        }
    }

    /// Consumes the token `expected`, or fails with a syntax error.
    fn expect(&mut self, expected: Token) -> Result<()> {
        if self.peek() == &expected {
            self.advance();
            Ok(())
        } else {
            Err(Error::Syntax {
                token_index: self.position,
                kind: SyntaxError::ExpectedToken { expected, found: self.peek().clone() },
            })
        }
    }
}

/// Returns whether `name` is reserved: a keyword, a boolean or null literal, or a type
/// name. Reserved names cannot be bound.
pub fn is_reserved_binding(name: &str) -> bool {
    Type::from_name(name).is_some() || matches!(
        name,
        "let"
            | "for"
            | "in"
            | "if"
            | "else"
            | "and"
            | "or"
            | "xor"
            | "not"
            | "True"
            | "False"
            | "None"
            | "true"
            | "false"
            | "null"
            | "fn"
    )
}

/// Compiles text with substitutions into an expression that produces the formatted
/// string.
///
/// The substitutions are those of [`Engine::format`](crate::Engine::format): `${expression}`
/// and `$name`, with `$$` for a literal `$`. Text that is entirely one `${...}` formula
/// compiles to that formula, whose value keeps its type. Other text becomes a call to
/// `list.fmt` on a list of its literal pieces and of functions, one per substitution.
///
/// The result is stricter than `format`: an unknown `$name` fails when evaluated, where
/// `format` keeps it as written.
///
/// # Errors
///
/// [`Error::UnclosedFormula`] for a `${` without its `}`, and lexical or syntax errors in
/// the substitutions.
pub fn compile_fmt(formula: &str) -> Result<Expr> {
    if let Some(expression) = fully_wrapped_formula(formula) {
        return compile_expr(&strip_formula_dollars(expression));
    }
    Ok(fmt_call(fmt_parts(formula)?))
}

/// Parses `formula` into an [`Expr`].
///
/// # Errors
///
/// Lexical and syntax errors.
pub fn compile_expr(formula: &str) -> Result<Expr> {
    let tokens = Tokenizer::new(formula);
    let parser = Parser::new(tokens.tokenize()?);
    parser.parse()
}
