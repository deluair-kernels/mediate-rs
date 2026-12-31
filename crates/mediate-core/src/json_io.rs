//! Pure-`std` JSON parser, serializer, and CSV formatter for causal mediation inputs/outputs.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::error::{MediateError, Result};
use crate::models::EffectEstimate;

/// Minimal JSON DOM value for dependency-free CLI serialization/deserialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic key order.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON document from a UTF-8 string.
    pub fn parse(input: &str) -> Result<Self> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        };
        p.skip_ws();
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(MediateError::ParseError(format!(
                "trailing characters at byte {}",
                p.pos
            )));
        }
        Ok(val)
    }

    /// Returns object field if `self` is an Object.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Extracts string slice.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extracts `f64` number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(x) => Some(*x),
            _ => None,
        }
    }

    /// Extracts `bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Extracts `usize`.
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Number(x) if *x >= 0.0 && x.fract() == 0.0 => Some(*x as usize),
            _ => None,
        }
    }

    /// Extracts `Vec<f64>` from a JSON array of numbers.
    pub fn as_f64_vec(&self) -> Result<Vec<f64>> {
        match self {
            Self::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for (i, v) in arr.iter().enumerate() {
                    let x = v.as_f64().ok_or_else(|| {
                        MediateError::ParseError(format!("expected number at array index {i}"))
                    })?;
                    out.push(x);
                }
                Ok(out)
            }
            _ => Err(MediateError::ParseError("expected JSON array".to_string())),
        }
    }

    /// Extracts `Vec<u64>` from a JSON array of non-negative integers.
    pub fn as_u64_vec(&self) -> Result<Vec<u64>> {
        match self {
            Self::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for (i, v) in arr.iter().enumerate() {
                    let x = v.as_f64().ok_or_else(|| {
                        MediateError::ParseError(format!("expected integer at array index {i}"))
                    })?;
                    if !(0.0..9007199254740992.0).contains(&x) || x.fract() != 0.0 {
                        return Err(MediateError::ParseError(format!(
                            "cluster id at index {i} must be an exact non-negative integer below 2^53"
                        )));
                    }
                    out.push(x as u64);
                }
                Ok(out)
            }
            _ => Err(MediateError::ParseError(
                "expected JSON array for cluster ids".to_string(),
            )),
        }
    }

    /// Serializes to compact or pretty JSON.
    pub fn to_json_string(&self, pretty: bool) -> String {
        let mut out = String::new();
        self.write_json(&mut out, pretty, 0);
        out
    }

    fn write_json(&self, out: &mut String, pretty: bool, indent: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if x.is_finite() {
                    let _ = write!(out, "{x}");
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_escaped_str(out, s),
            Self::Array(arr) => {
                if arr.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    item.write_json(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    write_escaped_str(out, k);
                    if pretty {
                        out.push_str(": ");
                    } else {
                        out.push(':');
                    }
                    v.write_json(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Result<u8> {
        let b =
            self.bytes.get(self.pos).copied().ok_or_else(|| {
                MediateError::ParseError("unexpected end of JSON input".to_string())
            })?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| MediateError::ParseError("unexpected EOF in JSON".to_string()))?;
        match b {
            b'n' => self.parse_lit(b"null", JsonValue::Null),
            b't' => self.parse_lit(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_lit(b"false", JsonValue::Bool(false)),
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' | b'{' => {
                if self.depth >= 128 {
                    return Err(MediateError::ParseError("excessive JSON nesting".into()));
                }
                self.depth += 1;
                let value = if b == b'[' {
                    self.parse_array()
                } else {
                    self.parse_object()
                };
                self.depth -= 1;
                value
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(MediateError::ParseError(format!(
                "unexpected byte '{}' at {}",
                other as char, self.pos
            ))),
        }
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(MediateError::ParseError(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        let q = self.next()?;
        if q != b'"' {
            return Err(MediateError::ParseError("expected '\"'".to_string()));
        }
        let mut s = String::new();
        loop {
            let b = self.next()?;
            match b {
                b'"' => return Ok(s),
                b'\\' => {
                    let esc = self.next()?;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'b' => s.push('\u{0008}'),
                        b'f' => s.push('\u{000C}'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err(MediateError::ParseError(
                                    "truncated unicode escape".to_string(),
                                ));
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| {
                                    MediateError::ParseError("invalid unicode escape".to_string())
                                })?;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| {
                                MediateError::ParseError(
                                    "invalid hex in unicode escape".to_string(),
                                )
                            })?;
                            self.pos += 4;
                            let ch = char::from_u32(code).ok_or_else(|| {
                                MediateError::ParseError("invalid unicode scalar".to_string())
                            })?;
                            s.push(ch);
                        }
                        _ => {
                            return Err(MediateError::ParseError(
                                "unknown escape sequence".to_string(),
                            ))
                        }
                    }
                }
                c if c < 0x80 => s.push(c as char),
                _ => {
                    // Multi-byte UTF-8 sequence starting at self.pos - 1
                    let start = self.pos - 1;
                    let mut end = self.pos;
                    while end < self.bytes.len() && (self.bytes[end] & 0xC0) == 0x80 {
                        end += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..end]).map_err(|_| {
                        MediateError::ParseError("invalid UTF-8 in JSON string".to_string())
                    })?;
                    s.push_str(slice);
                    self.pos = end;
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| MediateError::ParseError("invalid UTF-8 in number".to_string()))?;
        let val: f64 = s
            .parse()
            .map_err(|_| MediateError::ParseError(format!("invalid JSON number '{s}'")))?;
        if !val.is_finite() {
            return Err(MediateError::ParseError(format!(
                "non-finite JSON number '{s}'"
            )));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        let _ = self.next()?;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            let val = self.parse_value()?;
            arr.push(val);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b']' => return Ok(JsonValue::Array(arr)),
                other => {
                    return Err(MediateError::ParseError(format!(
                        "expected ',' or ']' in array, got '{}'",
                        other as char
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        let _ = self.next()?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next()? != b':' {
                return Err(MediateError::ParseError(
                    "expected ':' after object key".to_string(),
                ));
            }
            let val = self.parse_value()?;
            if map.insert(key, val).is_some() {
                return Err(MediateError::ParseError("duplicate JSON key".into()));
            }
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b'}' => return Ok(JsonValue::Object(map)),
                other => {
                    return Err(MediateError::ParseError(format!(
                        "expected ',' or '}}' in object, got '{}'",
                        other as char
                    )))
                }
            }
        }
    }
}

/// Converts a slice of `EffectEstimate` rows into a JSON array.
pub fn effects_to_json(rows: &[EffectEstimate]) -> JsonValue {
    let items = rows
        .iter()
        .map(|r| {
            let mut m = BTreeMap::new();
            m.insert("name".to_string(), JsonValue::String(r.name.clone()));
            m.insert("estimate".to_string(), JsonValue::Number(r.estimate));
            m.insert("std_error".to_string(), JsonValue::Number(r.std_error));
            m.insert("z_stat".to_string(), JsonValue::Number(r.z_stat));
            m.insert("p_value".to_string(), JsonValue::Number(r.p_value));
            m.insert("ci_low".to_string(), JsonValue::Number(r.ci_low));
            m.insert("ci_high".to_string(), JsonValue::Number(r.ci_high));
            JsonValue::Object(m)
        })
        .collect();
    JsonValue::Array(items)
}

/// Converts a vector of `f64` values to a JSON array.
pub fn f64_vec_to_json(vals: &[f64]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Number(v)).collect())
}

/// Formats `EffectEstimate` rows as CSV with header.
pub fn effects_to_csv(rows: &[EffectEstimate]) -> String {
    let mut out = String::from("name,estimate,std_error,z_stat,p_value,ci_low,ci_high\n");
    for r in rows {
        let _ = writeln!(
            out,
            "{},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12}",
            r.name, r.estimate, r.std_error, r.z_stat, r.p_value, r.ci_low, r.ci_high
        );
    }
    out
}
