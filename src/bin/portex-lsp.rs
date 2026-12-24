// Portex Language Server (LSP) — written in Rust, no external crates.
// Speaks JSON-RPC over stdio with Content-Length headers, per the LSP spec.
// Features: diagnostics, completion, hover, go-to-definition, document symbols.

use std::collections::HashMap;
use std::io::{BufRead, Read, Write};

// ---------- minimal JSON ----------
#[derive(Clone, Debug)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> &str {
        match self {
            Json::Str(s) => s,
            _ => "",
        }
    }
    fn as_num(&self) -> f64 {
        match self {
            Json::Num(n) => *n,
            _ => 0.0,
        }
    }
    fn stringify(&self) -> String {
        match self {
            Json::Null => "null".into(),
            Json::Bool(b) => b.to_string(),
            Json::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            Json::Str(s) => format!("\"{}\"", escape(s)),
            Json::Arr(items) => format!(
                "[{}]",
                items.iter().map(|i| i.stringify()).collect::<Vec<_>>().join(",")
            ),
            Json::Obj(pairs) => format!(
                "{{{}}}",
                pairs
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", escape(k), v.stringify()))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        }
    }
}

fn escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn skip_ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }
    fn parse(&mut self) -> Json {
        self.skip_ws();
        match self.chars.get(self.pos) {
            Some('{') => {
                self.pos += 1;
                let mut pairs = Vec::new();
                loop {
                    self.skip_ws();
                    if self.chars.get(self.pos) == Some(&'}') {
                        self.pos += 1;
                        break;
                    }
                    let key = match self.parse() {
                        Json::Str(s) => s,
                        _ => String::new(),
                    };
                    self.skip_ws();
                    if self.chars.get(self.pos) == Some(&':') {
                        self.pos += 1;
                    }
                    let value = self.parse();
                    pairs.push((key, value));
                    self.skip_ws();
                    if self.chars.get(self.pos) == Some(&',') {
                        self.pos += 1;
                    }
                }
                Json::Obj(pairs)
            }
            Some('[') => {
                self.pos += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    if self.chars.get(self.pos) == Some(&']') {
                        self.pos += 1;
                        break;
                    }
                    items.push(self.parse());
                    self.skip_ws();
                    if self.chars.get(self.pos) == Some(&',') {
                        self.pos += 1;
                    }
                }
                Json::Arr(items)
            }
            Some('"') => {
                self.pos += 1;
                let mut out = String::new();
                while self.pos < self.chars.len() && self.chars[self.pos] != '"' {
                    if self.chars[self.pos] == '\\' && self.pos + 1 < self.chars.len() {
                        self.pos += 1;
                        match self.chars[self.pos] {
                            'n' => out.push('\n'),
                            't' => out.push('\t'),
                            'r' => out.push('\r'),
                            'u' => {
                                let hex: String =
                                    self.chars[self.pos + 1..(self.pos + 5).min(self.chars.len())]
                                        .iter()
                                        .collect();
                                if let Ok(code) = u32::from_str_radix(&hex, 16) {
                                    if let Some(c) = char::from_u32(code) {
                                        out.push(c);
                                    }
                                }
                                self.pos += 4;
                            }
                            other => out.push(other),
                        }
                    } else {
                        out.push(self.chars[self.pos]);
                    }
                    self.pos += 1;
                }
                self.pos += 1;
                Json::Str(out)
            }
            Some(_) => {
                let start = self.pos;
                while self.pos < self.chars.len()
                    && !matches!(self.chars[self.pos], ',' | ']' | '}' | ' ' | '\n' | '\t' | '\r')
                {
                    self.pos += 1;
                }
                let word: String = self.chars[start..self.pos].iter().collect();
                match word.as_str() {
                    "true" => Json::Bool(true),
                    "false" => Json::Bool(false),
                    "null" => Json::Null,
                    _ => Json::Num(word.parse().unwrap_or(0.0)),
                }
            }
            None => Json::Null,
        }
    }
}

fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}
fn s(text: &str) -> Json {
    Json::Str(text.to_string())
}
fn n(value: f64) -> Json {
    Json::Num(value)
}

// ---------- Portex knowledge ----------
const KEYWORDS: &[(&str, &str)] = &[
    ("def", "Define a function: `def name(args):`"),
    ("class", "Define a class: `class Name:` or `class Child(Parent):`"),
    ("if", "Conditional block: `if condition:`"),
    ("elif", "Else-if branch"),
    ("else", "Fallback branch"),
    ("for", "Loop over a list or range: `for item in items:`"),
    ("while", "Loop while a condition is true"),
    ("return", "Return a value from a function"),
    ("import", "Import a library: `import math`"),
    ("from", "Import names: `from math import sqrt`"),
    ("try", "Try block for error handling"),
    ("except", "Handle an error from a try block"),
    ("finally", "Always runs after try/except"),
    ("with", "Context manager: `with open(file) as f:`"),
    ("lambda", "Anonymous function: `lambda x: x * 2`"),
    ("yield", "Yield a value from a generator function"),
    ("break", "Exit the current loop"),
    ("continue", "Skip to the next loop round"),
    ("pass", "Do nothing placeholder"),
    ("raise", "Raise an error"),
    ("assert", "Check a condition, error if false"),
    ("True", "Boolean true"),
    ("False", "Boolean false"),
    ("None", "No value"),
    ("and", "Logical AND"),
    ("or", "Logical OR"),
    ("not", "Logical NOT"),
    ("in", "Check membership: `x in list`"),
    ("is", "Identity check: `x is None`"),
];

const BUILTINS: &[(&str, &str)] = &[
    ("print", "print(...) — show values on screen"),
    ("input", "input(prompt) — read a line from the user"),
    ("len", "len(x) — length of a list, string, or dict"),
    ("range", "range(end) or range(start, end) — list of numbers"),
    ("type", "type(x) — type name of a value"),
    ("int", "int(x) — convert to a whole number"),
    ("float", "float(x) — convert to a decimal number"),
    ("str", "str(x) — convert to text"),
    ("abs", "abs(x) — absolute value"),
    ("sum", "sum(list) — add all numbers"),
    ("min", "min(...) — smallest value"),
    ("max", "max(...) — largest value"),
    ("sorted", "sorted(list) — new sorted list"),
    ("reversed", "reversed(list) — new reversed list"),
    ("enumerate", "enumerate(list) — [index, value] pairs"),
    ("zip", "zip(a, b) — pair up two lists"),
    ("map", "map(fn, list) — apply fn to every item"),
    ("filter", "filter(fn, list) — keep items where fn is true"),
    ("open", "open(path, mode) — open a file"),
    ("chr", "chr(code) — character from a code"),
    ("ord", "ord(char) — code of a character"),
    ("hex", "hex(n) — hexadecimal text"),
    ("bin", "bin(n) — binary text"),
    ("round", "round(x, places) — round a number"),
    ("pow", "pow(base, exp) — power"),
    ("any", "any(list) — true if any item is true"),
    ("all", "all(list) — true if every item is true"),
    ("list", "list(x) — convert to a list"),
    ("dict", "dict() — empty dictionary"),
    ("set", "set(list) — unique values"),
    ("tuple", "tuple(list) — tuple from a list"),
    ("bool", "bool(x) — convert to true/false"),
];

const MODULES: &[(&str, &str)] = &[
    ("math", "Math library: sqrt, sin, cos, factorial, gcd, pi, e..."),
    ("random", "Random library: randint, choice, shuffle, uniform..."),
    ("time", "Time library: sleep, time, ctime"),
    ("json", "JSON library: dumps, loads"),
    ("os", "OS library: getcwd, listdir, getenv, path.exists..."),
    ("sys", "System library: argv, platform, version, exit"),
    ("string", "String constants: ascii_letters, digits..."),
    ("datetime", "Date/time library: now, today"),
    ("collections", "Collections library: Counter"),
    ("itertools", "Iteration library: chain, combinations, permutations"),
    ("re", "Pattern library: search, findall, sub, split"),
    ("base64", "Base64 library: b64encode, b64decode"),
    ("csv", "CSV library: parse"),
    ("statistics", "Statistics library: mean, median, mode, stdev"),
    ("requests", "Web library: get(url)"),
    ("pathlib", "Path library: Path(file).read_text()"),
    ("hashlib", "Hash library: sha256, md5"),
    ("ai", "AI library: tensors, matmul, layers, autograd, transformer training and generation"),
];

// ---------- document analysis ----------
struct Symbol {
    name: String,
    kind: &'static str, // function | class | variable
    line: usize,
    character: usize,
    detail: String,
}

fn symbols(text: &str) -> Vec<Symbol> {
    let mut out = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let trimmed = line.trim_start();
        let indent = line.len() - trimmed.len();
        for (keyword, kind) in [("def ", "function"), ("class ", "class")] {
            if let Some(rest) = trimmed.strip_prefix(keyword) {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    out.push(Symbol {
                        character: indent + keyword.len(),
                        line: line_no,
                        detail: trimmed.trim_end_matches(':').to_string(),
                        name,
                        kind,
                    });
                }
            }
        }
        // simple assignment at any level: name = ...
        if indent == 0 {
            if let Some(eq) = trimmed.find('=') {
                let lhs = trimmed[..eq].trim();
                if !lhs.is_empty()
                    && lhs.chars().all(|c| c.is_alphanumeric() || c == '_')
                    && !trimmed[eq..].starts_with("==")
                {
                    out.push(Symbol {
                        name: lhs.to_string(),
                        kind: "variable",
                        line: line_no,
                        character: indent,
                        detail: trimmed.to_string(),
                    });
                }
            }
        }
    }
    out
}

fn diagnostics(text: &str) -> Vec<Json> {
    let mut out = Vec::new();
    let mut stack: Vec<(char, usize, usize)> = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let mut in_string: Option<char> = None;
        let mut escaped = false;
        for (col, c) in line.chars().enumerate() {
            if let Some(quote) = in_string {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == quote {
                    in_string = None;
                }
                continue;
            }
            match c {
                '"' | '\'' => in_string = Some(c),
                '#' => break,
                '(' | '[' | '{' => stack.push((c, line_no, col)),
                ')' | ']' | '}' => {
                    let want = match c {
                        ')' => '(',
                        ']' => '[',
                        _ => '{',
                    };
                    match stack.pop() {
                        Some((open, _, _)) if open == want => {}
                        _ => out.push(diagnostic(
                            line_no,
                            col,
                            col + 1,
                            1.0,
                            &format!("Unmatched '{c}'"),
                        )),
                    }
                }
                _ => {}
            }
        }
        if let Some(quote) = in_string {
            out.push(diagnostic(
                line_no,
                line.len().saturating_sub(1),
                line.len(),
                1.0,
                &format!("Unterminated string, missing closing {quote}"),
            ));
        }
        let trimmed = line.trim();
        for keyword in ["def ", "class ", "if ", "elif ", "else", "for ", "while ", "try", "except", "finally", "with "] {
            if trimmed.starts_with(keyword)
                && !trimmed.ends_with(':')
                && !trimmed.contains('{')
                && !trimmed.is_empty()
            {
                out.push(diagnostic(
                    line_no,
                    line.len().saturating_sub(1),
                    line.len(),
                    2.0,
                    &format!("Portex block should end with ':' — `{trimmed}:`"),
                ));
                break;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("import ") {
            let module = rest.split_whitespace().next().unwrap_or("");
            if !MODULES.iter().any(|(name, _)| *name == module) {
                let col = line.find(module).unwrap_or(0);
                out.push(diagnostic(
                    line_no,
                    col,
                    col + module.len(),
                    2.0,
                    &format!(
                        "Unknown module '{module}'. Available: {}",
                        MODULES.iter().map(|(m, _)| *m).collect::<Vec<_>>().join(", ")
                    ),
                ));
            }
        }
    }
    for (open, line_no, col) in stack {
        out.push(diagnostic(
            line_no,
            col,
            col + 1,
            1.0,
            &format!("Unclosed '{open}'"),
        ));
    }
    out
}

fn diagnostic(line: usize, start: usize, end: usize, severity: f64, message: &str) -> Json {
    obj(vec![
        (
            "range",
            obj(vec![
                ("start", obj(vec![("line", n(line as f64)), ("character", n(start as f64))])),
                ("end", obj(vec![("line", n(line as f64)), ("character", n(end as f64))])),
            ]),
        ),
        ("severity", n(severity)),
        ("source", s("portex")),
        ("message", s(message)),
    ])
}

fn word_at(text: &str, line: usize, character: usize) -> String {
    let Some(line_text) = text.lines().nth(line) else {
        return String::new();
    };
    let chars: Vec<char> = line_text.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    let mut start = character.min(chars.len().saturating_sub(1));
    while start > 0 && (chars[start - 1].is_alphanumeric() || chars[start - 1] == '_') {
        start -= 1;
    }
    let mut end = character.min(chars.len());
    while end < chars.len() && (chars[end].is_alphanumeric() || chars[end] == '_') {
        end += 1;
    }
    if start >= end {
        return String::new();
    }
    chars[start..end].iter().collect()
}

// ---------- server ----------
fn send(stdout: &mut dyn Write, message: &Json) {
    let body = message.stringify();
    let _ = write!(stdout, "Content-Length: {}\r\n\r\n{}", body.len(), body);
    let _ = stdout.flush();
}

fn main() {
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = std::io::stdout().lock();
    let mut documents: HashMap<String, String> = HashMap::new();
    let mut shutdown = false;

    loop {
        // read headers
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => return,
                Ok(_) => {}
                Err(_) => return,
            }
            let line = line.trim_end();
            if line.is_empty() {
                break;
            }
            if let Some(value) = line.strip_prefix("Content-Length:") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
        if content_length == 0 {
            continue;
        }
        let mut buffer = vec![0u8; content_length];
        if reader.read_exact(&mut buffer).is_err() {
            return;
        }
        let text = String::from_utf8_lossy(&buffer).to_string();
        let mut parser = Parser {
            chars: text.chars().collect(),
            pos: 0,
        };
        let message = parser.parse();
        let method = message.get("method").map(|m| m.as_str().to_string()).unwrap_or_default();
        let id = message.get("id").cloned();
        let params = message.get("params").cloned().unwrap_or(Json::Null);

        let reply = |stdout: &mut dyn Write, result: Json| {
            if let Some(id) = &id {
                send(
                    stdout,
                    &obj(vec![
                        ("jsonrpc", s("2.0")),
                        ("id", id.clone()),
                        ("result", result),
                    ]),
                );
            }
        };

        match method.as_str() {
            "initialize" => reply(
                &mut stdout,
                obj(vec![
                    (
                        "capabilities",
                        obj(vec![
                            ("textDocumentSync", n(1.0)),
                            ("hoverProvider", Json::Bool(true)),
                            ("definitionProvider", Json::Bool(true)),
                            ("documentSymbolProvider", Json::Bool(true)),
                            (
                                "completionProvider",
                                obj(vec![(
                                    "triggerCharacters",
                                    Json::Arr(vec![s("."), s(" ")]),
                                )]),
                            ),
                        ]),
                    ),
                    (
                        "serverInfo",
                        obj(vec![("name", s("portex-lsp")), ("version", s("0.10.0"))]),
                    ),
                ]),
            ),
            "initialized" => {}
            "shutdown" => {
                shutdown = true;
                reply(&mut stdout, Json::Null);
            }
            "exit" => std::process::exit(if shutdown { 0 } else { 1 }),
            "textDocument/didOpen" | "textDocument/didChange" => {
                let doc = params.get("textDocument").cloned().unwrap_or(Json::Null);
                let uri = doc.get("uri").map(|u| u.as_str().to_string()).unwrap_or_default();
                let content = if method == "textDocument/didOpen" {
                    doc.get("text").map(|t| t.as_str().to_string()).unwrap_or_default()
                } else {
                    match params.get("contentChanges") {
                        Some(Json::Arr(changes)) => changes
                            .last()
                            .and_then(|c| c.get("text"))
                            .map(|t| t.as_str().to_string())
                            .unwrap_or_default(),
                        _ => String::new(),
                    }
                };
                documents.insert(uri.clone(), content.clone());
                send(
                    &mut stdout,
                    &obj(vec![
                        ("jsonrpc", s("2.0")),
                        ("method", s("textDocument/publishDiagnostics")),
                        (
                            "params",
                            obj(vec![
                                ("uri", s(&uri)),
                                ("diagnostics", Json::Arr(diagnostics(&content))),
                            ]),
                        ),
                    ]),
                );
            }
            "textDocument/didClose" => {
                let doc = params.get("textDocument").cloned().unwrap_or(Json::Null);
                let uri = doc.get("uri").map(|u| u.as_str().to_string()).unwrap_or_default();
                documents.remove(&uri);
                send(
                    &mut stdout,
                    &obj(vec![
                        ("jsonrpc", s("2.0")),
                        ("method", s("textDocument/publishDiagnostics")),
                        (
                            "params",
                            obj(vec![("uri", s(&uri)), ("diagnostics", Json::Arr(vec![]))]),
                        ),
                    ]),
                );
            }
            "textDocument/completion" => {
                let uri = params
                    .get("textDocument")
                    .and_then(|d| d.get("uri"))
                    .map(|u| u.as_str().to_string())
                    .unwrap_or_default();
                let mut items = Vec::new();
                for (name, doc) in KEYWORDS {
                    items.push(completion_item(name, 14.0, doc));
                }
                for (name, doc) in BUILTINS {
                    items.push(completion_item(name, 3.0, doc));
                }
                for (name, doc) in MODULES {
                    items.push(completion_item(name, 9.0, doc));
                }
                if let Some(text) = documents.get(&uri) {
                    for symbol in symbols(text) {
                        let kind = match symbol.kind {
                            "function" => 3.0,
                            "class" => 7.0,
                            _ => 6.0,
                        };
                        items.push(completion_item(&symbol.name, kind, &symbol.detail));
                    }
                }
                reply(&mut stdout, Json::Arr(items));
            }
            "textDocument/hover" => {
                let (uri, line, character) = position(&params);
                let word = documents
                    .get(&uri)
                    .map(|text| word_at(text, line, character))
                    .unwrap_or_default();
                let doc = KEYWORDS
                    .iter()
                    .chain(BUILTINS.iter())
                    .chain(MODULES.iter())
                    .find(|(name, _)| *name == word)
                    .map(|(_, doc)| doc.to_string())
                    .or_else(|| {
                        documents.get(&uri).and_then(|text| {
                            symbols(text)
                                .into_iter()
                                .find(|symbol| symbol.name == word)
                                .map(|symbol| format!("{} {} — {}", symbol.kind, symbol.name, symbol.detail))
                        })
                    });
                match doc {
                    Some(doc) => reply(
                        &mut stdout,
                        obj(vec![(
                            "contents",
                            obj(vec![
                                ("kind", s("markdown")),
                                ("value", s(&format!("**{word}**\n\n{doc}"))),
                            ]),
                        )]),
                    ),
                    None => reply(&mut stdout, Json::Null),
                }
            }
            "textDocument/definition" => {
                let (uri, line, character) = position(&params);
                let word = documents
                    .get(&uri)
                    .map(|text| word_at(text, line, character))
                    .unwrap_or_default();
                let found = documents.get(&uri).and_then(|text| {
                    symbols(text).into_iter().find(|symbol| symbol.name == word)
                });
                match found {
                    Some(symbol) => reply(
                        &mut stdout,
                        obj(vec![
                            ("uri", s(&uri)),
                            (
                                "range",
                                obj(vec![
                                    (
                                        "start",
                                        obj(vec![
                                            ("line", n(symbol.line as f64)),
                                            ("character", n(symbol.character as f64)),
                                        ]),
                                    ),
                                    (
                                        "end",
                                        obj(vec![
                                            ("line", n(symbol.line as f64)),
                                            (
                                                "character",
                                                n((symbol.character + symbol.name.len()) as f64),
                                            ),
                                        ]),
                                    ),
                                ]),
                            ),
                        ]),
                    ),
                    None => reply(&mut stdout, Json::Null),
                }
            }
            "textDocument/documentSymbol" => {
                let uri = params
                    .get("textDocument")
                    .and_then(|d| d.get("uri"))
                    .map(|u| u.as_str().to_string())
                    .unwrap_or_default();
                let items = documents
                    .get(&uri)
                    .map(|text| {
                        symbols(text)
                            .into_iter()
                            .map(|symbol| {
                                let kind = match symbol.kind {
                                    "function" => 12.0,
                                    "class" => 5.0,
                                    _ => 13.0,
                                };
                                let range = obj(vec![
                                    (
                                        "start",
                                        obj(vec![
                                            ("line", n(symbol.line as f64)),
                                            ("character", n(symbol.character as f64)),
                                        ]),
                                    ),
                                    (
                                        "end",
                                        obj(vec![
                                            ("line", n(symbol.line as f64)),
                                            (
                                                "character",
                                                n((symbol.character + symbol.name.len()) as f64),
                                            ),
                                        ]),
                                    ),
                                ]);
                                obj(vec![
                                    ("name", s(&symbol.name)),
                                    ("detail", s(&symbol.detail)),
                                    ("kind", n(kind)),
                                    ("range", range.clone()),
                                    ("selectionRange", range),
                                ])
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                reply(&mut stdout, Json::Arr(items));
            }
            _ => {
                if id.is_some() {
                    reply(&mut stdout, Json::Null);
                }
            }
        }
    }
}

fn completion_item(label: &str, kind: f64, detail: &str) -> Json {
    obj(vec![
        ("label", s(label)),
        ("kind", n(kind)),
        ("detail", s(detail)),
    ])
}

fn position(params: &Json) -> (String, usize, usize) {
    let uri = params
        .get("textDocument")
        .and_then(|d| d.get("uri"))
        .map(|u| u.as_str().to_string())
        .unwrap_or_default();
    let pos = params.get("position").cloned().unwrap_or(Json::Null);
    let line = pos.get("line").map(|v| v.as_num() as usize).unwrap_or(0);
    let character = pos
        .get("character")
        .map(|v| v.as_num() as usize)
        .unwrap_or(0);
    (uri, line, character)
}
