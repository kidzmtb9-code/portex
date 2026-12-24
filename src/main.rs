// Portex — a small programming language created by Pragyan Basnet.
// Interpreter written in Rust: lexer -> parser (AST) -> tree-walking interpreter.
//
// Usage: portex <file.px>

use std::cell::RefCell;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::process::exit;
use std::rc::Rc;
mod ai;
mod codegen;

// ---------------- Lexer ----------------
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Ident(String),
    Let,
    Fn,
    If,
    Else,
    While,
    For,
    In,
    Class,
    Try,
    Except,
    Import,
    Break,
    Continue,
    Pass,
    Lambda,
    Yield,
    With,
    As,
    Raise,
    Finally,
    Assert,
    At,
    Return,
    True,
    False,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Eq,
    EqEq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AndAnd,
    OrOr,
    Bang,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Colon,
    Dot,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    Eof,
}

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < chars.len() {
        let c = chars[i];
        match c {
            ' ' | '\t' | '\r' | '\n' => i += 1,
            '/' if i + 1 < chars.len() && chars[i + 1] == '/' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '#' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '+' if i + 1 < chars.len() && chars[i + 1] == '=' => { toks.push(Tok::PlusEq); i += 2; }
            '+' => { toks.push(Tok::Plus); i += 1; }
            '-' if i + 1 < chars.len() && chars[i + 1] == '=' => { toks.push(Tok::MinusEq); i += 2; }
            '-' => { toks.push(Tok::Minus); i += 1; }
            '*' if i + 1 < chars.len() && chars[i + 1] == '=' => { toks.push(Tok::StarEq); i += 2; }
            '*' => { toks.push(Tok::Star); i += 1; }
            '/' if i + 1 < chars.len() && chars[i + 1] == '=' => { toks.push(Tok::SlashEq); i += 2; }
            '/' => { toks.push(Tok::Slash); i += 1; }
            '%' => { toks.push(Tok::Percent); i += 1; }
            '(' => { toks.push(Tok::LParen); i += 1; }
            ')' => { toks.push(Tok::RParen); i += 1; }
            '{' => { toks.push(Tok::LBrace); i += 1; }
            '[' => { toks.push(Tok::LBracket); i += 1; }
            ']' => { toks.push(Tok::RBracket); i += 1; }
            '}' => { toks.push(Tok::RBrace); i += 1; }
            ',' => { toks.push(Tok::Comma); i += 1; }
            '@' => { toks.push(Tok::At); i += 1; }
            ':' => { toks.push(Tok::Colon); i += 1; }
            '.' if !(i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) => { toks.push(Tok::Dot); i += 1; }
            ';' => { toks.push(Tok::Semi); i += 1; }
            '=' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    toks.push(Tok::EqEq); i += 2;
                } else {
                    toks.push(Tok::Eq); i += 1;
                }
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    toks.push(Tok::NotEq); i += 2;
                } else {
                    toks.push(Tok::Bang); i += 1;
                }
            }
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    toks.push(Tok::LtEq); i += 2;
                } else {
                    toks.push(Tok::Lt); i += 1;
                }
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    toks.push(Tok::GtEq); i += 2;
                } else {
                    toks.push(Tok::Gt); i += 1;
                }
            }
            '&' => {
                if i + 1 < chars.len() && chars[i + 1] == '&' {
                    toks.push(Tok::AndAnd); i += 2;
                } else {
                    return Err("unexpected '&', did you mean '&&'?".into());
                }
            }
            '|' => {
                if i + 1 < chars.len() && chars[i + 1] == '|' {
                    toks.push(Tok::OrOr); i += 2;
                } else {
                    return Err("unexpected '|', did you mean '||'?".into());
                }
            }
            '"' | '\'' => {
                let quote = c;
                i += 1;
                let mut s = String::new();
                while i < chars.len() && chars[i] != quote {
                    if chars[i] == '\\' && i + 1 < chars.len() {
                        i += 1;
                        s.push(match chars[i] {
                            'n' => '\n',
                            't' => '\t',
                            other => other,
                        });
                    } else {
                        s.push(chars[i]);
                    }
                    i += 1;
                }
                if i >= chars.len() {
                    return Err("unterminated string".into());
                }
                i += 1;
                toks.push(Tok::Str(s));
            }
            c if c.is_ascii_digit() => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let text: String = chars[start..i].iter().collect();
                toks.push(Tok::Num(text.parse().map_err(|_| format!("bad number {text}"))?));
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                toks.push(match word.as_str() {
                    "let" => Tok::Let,
                    "fn" => Tok::Fn,
                    "if" => Tok::If,
                    "else" => Tok::Else,
                    "while" => Tok::While,
                    "for" => Tok::For,
                    "class" => Tok::Class,
                    "try" => Tok::Try,
                    "except" => Tok::Except,
                    "import" => Tok::Import,
                    "break" => Tok::Break,
                    "continue" => Tok::Continue,
                    "pass" => Tok::Pass,
                    "lambda" => Tok::Lambda,
                    "yield" => Tok::Yield,
                    "with" => Tok::With,
                    "as" => Tok::As,
                    "raise" => Tok::Raise,
                    "finally" => Tok::Finally,
                    "assert" => Tok::Assert,
                    "in" => Tok::In,
                    "return" => Tok::Return,
                    "true" | "True" => Tok::True,
                    "false" | "False" => Tok::False,
                    "def" => Tok::Fn,
                    "and" => Tok::AndAnd,
                    "or" => Tok::OrOr,
                    "not" => Tok::Bang,
                    "None" | "nil" => Tok::Ident("__nil__".into()),
                    _ => Tok::Ident(word),
                });
            }
            other => return Err(format!("unexpected character '{other}'")),
        }
    }
    toks.push(Tok::Eof);
    Ok(toks)
}

// ---------------- AST ----------------
#[derive(Debug, Clone)]
pub(crate) enum Expr {
    Num(f64),
    Str(String),
    Bool(bool),
    Var(String),
    Unary(String, Box<Expr>),
    Binary(Box<Expr>, String, Box<Expr>),
    Call(Box<Expr>, Vec<Expr>),
    Array(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Index(Box<Expr>, Box<Expr>),
    Method(Box<Expr>, String, Vec<Expr>),
    Attr(Box<Expr>, String),
    Comprehension(Box<Expr>, String, Box<Expr>, Option<Box<Expr>>),
    Lambda(Vec<String>, Box<Expr>),
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone)]
pub(crate) enum Stmt {
    Let(String, Expr),
    Assign(String, Expr),
    FnDecl(String, Vec<String>, Vec<Stmt>),
    If(Expr, Vec<Stmt>, Option<Vec<Stmt>>),
    While(Expr, Vec<Stmt>),
    For(String, Expr, Vec<Stmt>),
    AssignIndex(String, Expr, Expr),
    ClassDecl(String, Option<String>, Vec<Stmt>),
    TryExcept(Vec<Stmt>, Vec<Stmt>),
    Import(String, Option<String>),
    FromImport(String, Vec<String>),
    AssignAttr(String, String, Expr),
    Break,
    Continue,
    Pass,
    Yield(Expr),
    With(Expr, String, Vec<Stmt>),
    Raise(Expr),
    Assert(Expr),
    Decorated(String, Box<Stmt>),
    Return(Expr),
    ExprStmt(Expr),
}

// ---------------- Parser ----------------
struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos]
    }
    fn next(&mut self) -> Tok {
        let t = self.toks[self.pos].clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }
    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == t {
            self.next();
            true
        } else {
            false
        }
    }
    fn expect(&mut self, t: &Tok) -> Result<(), String> {
        if self.eat(t) {
            Ok(())
        } else {
            Err(format!("expected {t:?}, found {:?}", self.peek()))
        }
    }
    fn ident(&mut self) -> Result<String, String> {
        match self.next() {
            Tok::Ident(name) => Ok(name),
            other => Err(format!("expected a name, found {other:?}")),
        }
    }
    fn skip_semis(&mut self) {
        while self.eat(&Tok::Semi) {}
    }

    fn program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        self.skip_semis();
        while *self.peek() != Tok::Eof {
            stmts.push(self.statement()?);
            self.skip_semis();
        }
        Ok(stmts)
    }

    fn block(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        self.skip_semis();
        while *self.peek() != Tok::RBrace {
            if *self.peek() == Tok::Eof {
                return Err("missing closing '}'".into());
            }
            stmts.push(self.statement()?);
            self.skip_semis();
        }
        self.expect(&Tok::RBrace)?;
        Ok(stmts)
    }

    fn statement(&mut self) -> Result<Stmt, String> {
        match self.peek().clone() {
            Tok::Let => {
                self.next();
                let name = self.ident()?;
                self.expect(&Tok::Eq)?;
                Ok(Stmt::Let(name, self.expression()?))
            }
            Tok::Fn => {
                self.next();
                let name = self.ident()?;
                self.expect(&Tok::LParen)?;
                let mut params = Vec::new();
                if *self.peek() != Tok::RParen {
                    loop {
                        params.push(self.ident()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                }
                self.expect(&Tok::RParen)?;
                let body = self.block()?;
                Ok(Stmt::FnDecl(name, params, body))
            }
            Tok::If => {
                self.next();
                let cond = self.expression()?;
                let then = self.block()?;
                let els = if self.eat(&Tok::Else) {
                    if *self.peek() == Tok::If {
                        Some(vec![self.statement()?])
                    } else {
                        Some(self.block()?)
                    }
                } else {
                    None
                };
                Ok(Stmt::If(cond, then, els))
            }
            Tok::While => {
                self.next();
                let cond = self.expression()?;
                let body = self.block()?;
                Ok(Stmt::While(cond, body))
            }
            Tok::For => {
                self.next();
                let name = self.ident()?;
                self.expect(&Tok::In)?;
                let iterable = self.expression()?;
                let body = self.block()?;
                Ok(Stmt::For(name, iterable, body))
            }
            Tok::Class => {
                self.next();
                let name = self.ident()?;
                let mut parent = None;
                if self.eat(&Tok::LParen) {
                    if *self.peek() != Tok::RParen {
                        parent = Some(self.ident()?);
                        while *self.peek() != Tok::RParen && *self.peek() != Tok::Eof {
                            self.next();
                        }
                    }
                    self.expect(&Tok::RParen)?;
                }
                let body = self.block()?;
                Ok(Stmt::ClassDecl(name, parent, body))
            }
            Tok::Try => {
                self.next();
                let body = self.block()?;
                self.expect(&Tok::Except)?;
                // optional exception name / (Type) before block
                if *self.peek() != Tok::LBrace {
                    while *self.peek() != Tok::LBrace && *self.peek() != Tok::Eof {
                        self.next();
                    }
                }
                let handler = self.block()?;
                if self.eat(&Tok::Finally) {
                    let fin = self.block()?;
                    let mut combined = body;
                    combined.extend(fin.clone());
                    let mut handler2 = handler;
                    handler2.extend(fin);
                    return Ok(Stmt::TryExcept(combined, handler2));
                }
                Ok(Stmt::TryExcept(body, handler))
            }
            Tok::Import => {
                self.next();
                let name = self.ident()?;
                let alias = if self.eat(&Tok::As) { Some(self.ident()?) } else { None };
                Ok(Stmt::Import(name, alias))
            }
            Tok::Ident(ref word) if word == "from" => {
                self.next();
                let module = self.ident()?;
                self.expect(&Tok::Import)?;
                let mut names = Vec::new();
                loop {
                    names.push(self.ident()?);
                    if !self.eat(&Tok::Comma) { break; }
                }
                Ok(Stmt::FromImport(module, names))
            }
            Tok::Break => {
                self.next();
                Ok(Stmt::Break)
            }
            Tok::Continue => {
                self.next();
                Ok(Stmt::Continue)
            }
            Tok::Pass => {
                self.next();
                Ok(Stmt::Pass)
            }
            Tok::Yield => {
                self.next();
                Ok(Stmt::Yield(self.expression()?))
            }
            Tok::Raise => {
                self.next();
                Ok(Stmt::Raise(self.expression()?))
            }
            Tok::Assert => {
                self.next();
                Ok(Stmt::Assert(self.expression()?))
            }
            Tok::With => {
                self.next();
                let expr = self.expression()?;
                self.expect(&Tok::As)?;
                let name = self.ident()?;
                let body = self.block()?;
                Ok(Stmt::With(expr, name, body))
            }
            Tok::At => {
                self.next();
                let decorator = self.ident()?;
                let inner = self.statement()?;
                Ok(Stmt::Decorated(decorator, Box::new(inner)))
            }
            Tok::Return => {
                self.next();
                Ok(Stmt::Return(self.expression()?))
            }
            Tok::Ident(name) => {
                // augmented assignment: name += expr
                if matches!(self.toks.get(self.pos + 1), Some(Tok::PlusEq | Tok::MinusEq | Tok::StarEq | Tok::SlashEq)) {
                    self.next();
                    let op = match self.next() {
                        Tok::PlusEq => "+",
                        Tok::MinusEq => "-",
                        Tok::StarEq => "*",
                        _ => "/",
                    };
                    let value = self.expression()?;
                    return Ok(Stmt::Assign(
                        name.clone(),
                        Expr::Binary(Box::new(Expr::Var(name)), op.into(), Box::new(value)),
                    ));
                }
                // attribute assignment: name.attr = ...
                if self.toks.get(self.pos + 1) == Some(&Tok::Dot)
                    && matches!(self.toks.get(self.pos + 2), Some(Tok::Ident(_)))
                    && self.toks.get(self.pos + 3) == Some(&Tok::Eq)
                {
                    self.next();
                    self.next();
                    let attr = self.ident()?;
                    self.expect(&Tok::Eq)?;
                    let value = self.expression()?;
                    return Ok(Stmt::AssignAttr(name, attr, value));
                }
                // index assignment lookahead: name[expr] = ...
                if self.toks.get(self.pos + 1) == Some(&Tok::LBracket) {
                    let mut depth = 0i32;
                    let mut j = self.pos + 1;
                    let mut is_assign = false;
                    while j < self.toks.len() {
                        match self.toks[j] {
                            Tok::LBracket => depth += 1,
                            Tok::RBracket => {
                                depth -= 1;
                                if depth == 0 {
                                    is_assign = self.toks.get(j + 1) == Some(&Tok::Eq);
                                    break;
                                }
                            }
                            Tok::Eof => break,
                            _ => {}
                        }
                        j += 1;
                    }
                    if is_assign {
                        self.next();
                        self.next();
                        let index = self.expression()?;
                        self.expect(&Tok::RBracket)?;
                        self.expect(&Tok::Eq)?;
                        let value = self.expression()?;
                        return Ok(Stmt::AssignIndex(name, index, value));
                    }
                    Ok(Stmt::ExprStmt(self.expression()?))
                } else if self.toks.get(self.pos + 1) == Some(&Tok::Eq) {
                    self.next();
                    self.next();
                    Ok(Stmt::Assign(name, self.expression()?))
                } else {
                    Ok(Stmt::ExprStmt(self.expression()?))
                }
            }
            _ => Ok(Stmt::ExprStmt(self.expression()?)),
        }
    }

    fn expression(&mut self) -> Result<Expr, String> {
        let expr = self.or_expr()?;
        // Ternary only when an `else` appears before a block/statement end,
        // so `x = 1` followed by an `if` statement is not misread.
        let is_ternary = if *self.peek() == Tok::If {
            let mut depth = 0i32;
            let mut found = false;
            for tok in &self.toks[self.pos + 1..] {
                match tok {
                    Tok::LParen | Tok::LBracket => depth += 1,
                    Tok::RParen | Tok::RBracket => depth -= 1,
                    Tok::Else if depth == 0 => {
                        found = true;
                        break;
                    }
                    Tok::LBrace | Tok::RBrace | Tok::Semi | Tok::Eof if depth == 0 => break,
                    _ => {}
                }
            }
            found
        } else {
            false
        };
        if is_ternary && self.eat(&Tok::If) {
            let cond = self.or_expr()?;
            self.expect(&Tok::Else)?;
            let other = self.expression()?;
            return Ok(Expr::Ternary(Box::new(expr), Box::new(cond), Box::new(other)));
        }
        Ok(expr)
    }
    fn or_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.and_expr()?;
        while self.eat(&Tok::OrOr) {
            let right = self.and_expr()?;
            left = Expr::Binary(Box::new(left), "||".into(), Box::new(right));
        }
        Ok(left)
    }
    fn and_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.equality()?;
        while self.eat(&Tok::AndAnd) {
            let right = self.equality()?;
            left = Expr::Binary(Box::new(left), "&&".into(), Box::new(right));
        }
        Ok(left)
    }
    fn equality(&mut self) -> Result<Expr, String> {
        let mut left = self.comparison()?;
        loop {
            let op = if self.eat(&Tok::EqEq) {
                "=="
            } else if self.eat(&Tok::NotEq) {
                "!="
            } else {
                break;
            };
            let right = self.comparison()?;
            left = Expr::Binary(Box::new(left), op.into(), Box::new(right));
        }
        Ok(left)
    }
    fn comparison(&mut self) -> Result<Expr, String> {
        let mut left = self.term()?;
        loop {
            let op = if self.eat(&Tok::In) {
                "in"
            } else if *self.peek() == Tok::Bang
                && self.toks.get(self.pos + 1) == Some(&Tok::In)
            {
                self.next();
                self.next();
                "not in"
            } else if *self.peek() == Tok::Ident("is".into()) {
                self.next();
                "is"
            } else if self.eat(&Tok::Lt) {
                "<"
            } else if self.eat(&Tok::LtEq) {
                "<="
            } else if self.eat(&Tok::Gt) {
                ">"
            } else if self.eat(&Tok::GtEq) {
                ">="
            } else {
                break;
            };
            let right = self.term()?;
            left = Expr::Binary(Box::new(left), op.into(), Box::new(right));
        }
        Ok(left)
    }
    fn term(&mut self) -> Result<Expr, String> {
        let mut left = self.factor()?;
        loop {
            let op = if self.eat(&Tok::Plus) {
                "+"
            } else if self.eat(&Tok::Minus) {
                "-"
            } else {
                break;
            };
            let right = self.factor()?;
            left = Expr::Binary(Box::new(left), op.into(), Box::new(right));
        }
        Ok(left)
    }
    fn factor(&mut self) -> Result<Expr, String> {
        let mut left = self.unary()?;
        loop {
            let op = if self.eat(&Tok::Star) {
                "*"
            } else if self.eat(&Tok::Slash) {
                "/"
            } else if self.eat(&Tok::Percent) {
                "%"
            } else {
                break;
            };
            let right = self.unary()?;
            left = Expr::Binary(Box::new(left), op.into(), Box::new(right));
        }
        Ok(left)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Minus) {
            Ok(Expr::Unary("-".into(), Box::new(self.unary()?)))
        } else if self.eat(&Tok::Bang) {
            Ok(Expr::Unary("!".into(), Box::new(self.unary()?)))
        } else {
            self.call()
        }
    }
    fn call(&mut self) -> Result<Expr, String> {
        let mut expr = self.primary()?;
        loop {
            if self.eat(&Tok::Dot) {
                let method = self.ident()?;
                if *self.peek() != Tok::LParen {
                    expr = Expr::Attr(Box::new(expr), method);
                    continue;
                }
                self.expect(&Tok::LParen)?;
                let mut args = Vec::new();
                if *self.peek() != Tok::RParen {
                    loop {
                        args.push(self.expression()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                }
                self.expect(&Tok::RParen)?;
                expr = Expr::Method(Box::new(expr), method, args);
                continue;
            }
            if self.eat(&Tok::LBracket) {
                if self.eat(&Tok::Colon) {
                    let end = if *self.peek() == Tok::RBracket {
                        None
                    } else {
                        Some(Box::new(self.expression()?))
                    };
                    self.expect(&Tok::RBracket)?;
                    expr = Expr::Slice(Box::new(expr), None, end);
                    continue;
                }
                let index = self.expression()?;
                if self.eat(&Tok::Colon) {
                    let end = if *self.peek() == Tok::RBracket {
                        None
                    } else {
                        Some(Box::new(self.expression()?))
                    };
                    self.expect(&Tok::RBracket)?;
                    expr = Expr::Slice(Box::new(expr), Some(Box::new(index)), end);
                    continue;
                }
                self.expect(&Tok::RBracket)?;
                expr = Expr::Index(Box::new(expr), Box::new(index));
                continue;
            }
            if !self.eat(&Tok::LParen) {
                break;
            }
            let mut args = Vec::new();
            if *self.peek() != Tok::RParen {
                loop {
                    args.push(self.expression()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
            }
            self.expect(&Tok::RParen)?;
            expr = Expr::Call(Box::new(expr), args);
        }
        Ok(expr)
    }
    fn primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Tok::Num(n) => Ok(Expr::Num(n)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::True => Ok(Expr::Bool(true)),
            Tok::False => Ok(Expr::Bool(false)),
            Tok::Lambda => {
                let mut params = Vec::new();
                if *self.peek() != Tok::Colon {
                    loop {
                        params.push(self.ident()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                }
                self.expect(&Tok::Colon)?;
                Ok(Expr::Lambda(params, Box::new(self.expression()?)))
            }
            Tok::Ident(name) => Ok(Expr::Var(name)),
            Tok::LBrace => {
                let mut pairs = Vec::new();
                if *self.peek() != Tok::RBrace {
                    let first = self.expression()?;
                    if *self.peek() != Tok::Colon {
                        let mut items = vec![first];
                        while self.eat(&Tok::Comma) {
                            if *self.peek() == Tok::RBrace {
                                break;
                            }
                            items.push(self.expression()?);
                        }
                        self.expect(&Tok::RBrace)?;
                        return Ok(Expr::Array(items));
                    }
                    self.expect(&Tok::Colon)?;
                    let first_value = self.expression()?;
                    pairs.push((first, first_value));
                    while self.eat(&Tok::Comma) {
                        if *self.peek() == Tok::RBrace {
                            break;
                        }
                        let key = self.expression()?;
                        self.expect(&Tok::Colon)?;
                        let value = self.expression()?;
                        pairs.push((key, value));
                    }
                }
                self.expect(&Tok::RBrace)?;
                Ok(Expr::Dict(pairs))
            }
            Tok::LBracket => {
                if *self.peek() == Tok::RBracket {
                    self.next();
                    return Ok(Expr::Array(Vec::new()));
                }
                let first = self.expression()?;
                if self.eat(&Tok::For) {
                    let var = self.ident()?;
                    self.expect(&Tok::In)?;
                    let iterable = self.or_expr()?;
                    let cond = if self.eat(&Tok::If) {
                        Some(Box::new(self.or_expr()?))
                    } else {
                        None
                    };
                    self.expect(&Tok::RBracket)?;
                    return Ok(Expr::Comprehension(Box::new(first), var, Box::new(iterable), cond));
                }
                let mut items = vec![first];
                while self.eat(&Tok::Comma) {
                    if *self.peek() == Tok::RBracket {
                        break;
                    }
                    items.push(self.expression()?);
                }
                self.expect(&Tok::RBracket)?;
                Ok(Expr::Array(items))
            }
            Tok::LParen => {
                if self.eat(&Tok::RParen) {
                    return Ok(Expr::Array(Vec::new()));
                }
                let e = self.expression()?;
                if self.eat(&Tok::Comma) {
                    let mut items = vec![e];
                    while *self.peek() != Tok::RParen {
                        items.push(self.expression()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    return Ok(Expr::Array(items));
                }
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            other => Err(format!("unexpected {other:?}")),
        }
    }
}

// ---------------- Interpreter ----------------
#[derive(Clone)]
enum Value {
    Num(f64),
    Str(String),
    Bool(bool),
    Nil,
    Array(Rc<RefCell<Vec<Value>>>),
    Dict(Rc<RefCell<Vec<(String, Value)>>>),
    Class(String, Vec<Stmt>),
    Object(String, Rc<RefCell<HashMap<String, Value>>>, Vec<Stmt>),
    Module(String),
    File(String, String),
    Builtin(String, String),
    Func(Vec<String>, Vec<Stmt>, Rc<RefCell<Env>>),
}

impl Value {
    fn display(&self) -> String {
        match self {
            Value::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            Value::Str(s) => s.clone(),
            Value::Bool(b) => b.to_string(),
            Value::Nil => "nil".into(),
            Value::Array(items) => {
                let parts: Vec<String> = items.borrow().iter().map(|v| v.display()).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Dict(pairs) => {
                let parts: Vec<String> = pairs
                    .borrow()
                    .iter()
                    .map(|(k, v)| format!("'{k}': {}", match v {
                        Value::Str(s) => format!("'{s}'"),
                        other => other.display(),
                    }))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            Value::Class(name, _) => format!("<class {name}>"),
            Value::Object(name, fields, _) => {
                let parts: Vec<String> = fields
                    .borrow()
                    .iter()
                    .map(|(k, v)| format!("{k}={}", v.display()))
                    .collect();
                format!("{name}({})", parts.join(", "))
            }
            Value::Module(name) => format!("<module {name}>"),
            Value::File(path, _) => format!("<file {path}>"),
            Value::Builtin(module, name) => format!("<function {module}.{name}>"),
            Value::Func(..) => "<function>".into(),
        }
    }
    fn truthy(&self) -> bool {
        match self {
            Value::Bool(b) => *b,
            Value::Nil => false,
            Value::Num(n) => *n != 0.0,
            _ => true,
        }
    }
    fn as_num(&self) -> Result<f64, String> {
        match self {
            Value::Num(n) => Ok(*n),
            other => Err(format!("expected a number, got {}", other.display())),
        }
    }
}

struct Env {
    vars: HashMap<String, Value>,
    parent: Option<Rc<RefCell<Env>>>,
}

impl Env {
    fn new(parent: Option<Rc<RefCell<Env>>>) -> Rc<RefCell<Env>> {
        Rc::new(RefCell::new(Env { vars: HashMap::new(), parent }))
    }
    fn get(env: &Rc<RefCell<Env>>, name: &str) -> Option<Value> {
        let (found, parent) = {
            let e = env.borrow();
            (e.vars.get(name).cloned(), e.parent.clone())
        };
        match found {
            Some(v) => Some(v),
            None => parent.and_then(|p| Env::get(&p, name)),
        }
    }
    fn set(env: &Rc<RefCell<Env>>, name: &str, value: Value) -> bool {
        let parent = {
            let mut e = env.borrow_mut();
            if e.vars.contains_key(name) {
                e.vars.insert(name.to_string(), value);
                return true;
            }
            e.parent.clone()
        };
        match parent {
            Some(p) => Env::set(&p, name, value),
            None => false,
        }
    }
}

enum Flow {
    Normal,
    Return(Value),
    Break,
    Continue,
    Yield(Value),
    Yielded(Vec<Value>),
}

fn eval(expr: &Expr, env: &Rc<RefCell<Env>>) -> Result<Value, String> {
    match expr {
        Expr::Num(n) => Ok(Value::Num(*n)),
        Expr::Str(s) => Ok(Value::Str(s.clone())),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Var(name) => {
            if name == "__nil__" {
                return Ok(Value::Nil);
            }
            Env::get(env, name).ok_or_else(|| format!("undefined variable '{name}'"))
        }
        Expr::Unary(op, inner) => {
            let v = eval(inner, env)?;
            match op.as_str() {
                "-" => Ok(Value::Num(-v.as_num()?)),
                "!" => Ok(Value::Bool(!v.truthy())),
                _ => Err(format!("unknown operator {op}")),
            }
        }
        Expr::Binary(left, op, right) => {
            // short-circuit logic
            if op == "&&" {
                let l = eval(left, env)?;
                if !l.truthy() {
                    return Ok(Value::Bool(false));
                }
                return Ok(Value::Bool(eval(right, env)?.truthy()));
            }
            if op == "||" {
                let l = eval(left, env)?;
                if l.truthy() {
                    return Ok(Value::Bool(true));
                }
                return Ok(Value::Bool(eval(right, env)?.truthy()));
            }
            let l = eval(left, env)?;
            let r = eval(right, env)?;
            match op.as_str() {
                "+" => match (&l, &r) {
                    (Value::Str(a), _) => Ok(Value::Str(format!("{}{}", a, r.display()))),
                    (_, Value::Str(b)) => Ok(Value::Str(format!("{}{}", l.display(), b))),
                    _ => Ok(Value::Num(l.as_num()? + r.as_num()?)),
                },
                "-" => Ok(Value::Num(l.as_num()? - r.as_num()?)),
                "*" => Ok(Value::Num(l.as_num()? * r.as_num()?)),
                "/" => {
                    let d = r.as_num()?;
                    if d == 0.0 {
                        Err("division by zero".into())
                    } else {
                        Ok(Value::Num(l.as_num()? / d))
                    }
                }
                "%" => Ok(Value::Num(l.as_num()? % r.as_num()?)),
                "==" => Ok(Value::Bool(l.display() == r.display())),
                "!=" => Ok(Value::Bool(l.display() != r.display())),
                "<" => Ok(Value::Bool(l.as_num()? < r.as_num()?)),
                "<=" => Ok(Value::Bool(l.as_num()? <= r.as_num()?)),
                ">" => Ok(Value::Bool(l.as_num()? > r.as_num()?)),
                ">=" => Ok(Value::Bool(l.as_num()? >= r.as_num()?)),
                "in" | "not in" => {
                    let found = match &r {
                        Value::Array(items) => items
                            .borrow()
                            .iter()
                            .any(|item| item.display() == l.display()),
                        Value::Str(text) => text.contains(&l.display()),
                        Value::Dict(pairs) => pairs.borrow().iter().any(|(k, _)| *k == l.display()),
                        _ => false,
                    };
                    Ok(Value::Bool(if op == "in" { found } else { !found }))
                }
                "is" => Ok(Value::Bool(l.display() == r.display())),
                _ => Err(format!("unknown operator {op}")),
            }
        }
        Expr::Array(items) => {
            let mut values = Vec::new();
            for item in items {
                values.push(eval(item, env)?);
            }
            Ok(Value::Array(Rc::new(RefCell::new(values))))
        }
        Expr::Index(target, index) => {
            let t = eval(target, env)?;
            let index_value = eval(index, env)?;
            let i = index_value.as_num().unwrap_or(0.0) as i64;
            match t {
                Value::Array(items) => {
                    let items = items.borrow();
                    let idx = if i < 0 { items.len() as i64 + i } else { i };
                    if idx < 0 || idx as usize >= items.len() {
                        Err(format!("array index {i} out of range (len {})", items.len()))
                    } else {
                        Ok(items[idx as usize].clone())
                    }
                }
                Value::Dict(pairs) => {
                    let key = match index_value.clone() {
                        Value::Str(s) => s,
                        other => other.display(),
                    };
                    pairs
                        .borrow()
                        .iter()
                        .find(|(k, _)| *k == key)
                        .map(|(_, v)| v.clone())
                        .ok_or_else(|| format!("key '{key}' not found"))
                }
                Value::Str(text) => {
                    let chars: Vec<char> = text.chars().collect();
                    let idx = if i < 0 { chars.len() as i64 + i } else { i };
                    if idx < 0 || idx as usize >= chars.len() {
                        Err(format!("string index {i} out of range"))
                    } else {
                        Ok(Value::Str(chars[idx as usize].to_string()))
                    }
                }
                other => Err(format!("cannot index {}", other.display())),
            }
        }
        Expr::Dict(pairs) => {
            let mut out = Vec::new();
            for (k, v) in pairs {
                out.push((eval(k, env)?.display(), eval(v, env)?));
            }
            Ok(Value::Dict(Rc::new(RefCell::new(out))))
        }
        Expr::Method(target, method, arg_exprs) => {
            let t = eval(target, env)?;
            let mut args = Vec::new();
            for a in arg_exprs {
                args.push(eval(a, env)?);
            }
            match t {
                Value::Object(class_name, fields, methods) => {
                    for stmt in &methods {
                        if let Stmt::FnDecl(mname, params, body) = stmt {
                            if mname == method {
                                let local = Env::new(Some(env.clone()));
                                let object = Value::Object(class_name.clone(), fields.clone(), methods.clone());
                                if let Some(first) = params.first() {
                                    local.borrow_mut().vars.insert(first.clone(), object);
                                }
                                for (param, arg) in params.iter().skip(1).zip(args.iter()) {
                                    local.borrow_mut().vars.insert(param.clone(), arg.clone());
                                }
                                return match exec_block(body, &local)? {
                                    Flow::Return(v) => Ok(v),
                                    Flow::Yielded(values) => {
                                        Ok(Value::Array(Rc::new(RefCell::new(values))))
                                    }
                                    _ => Ok(Value::Nil),
                                };
                            }
                        }
                    }
                    Err(format!("{class_name} object has no method '{method}'"))
                }
                Value::Module(ref module) => call_module(module, method, args),
                other => call_method(other, method, args),
            }
        }
        Expr::Attr(target, attr) => {
            let t = eval(target, env)?;
            match t {
                Value::Object(_, fields, _) => fields
                    .borrow()
                    .get(attr)
                    .cloned()
                    .ok_or_else(|| format!("object has no attribute '{attr}'")),
                Value::Module(ref name) => {
                    let constant = match (name.as_str(), attr.as_str()) {
                        ("math", "pi") => Some(Value::Num(std::f64::consts::PI)),
                        ("math", "e") => Some(Value::Num(std::f64::consts::E)),
                        ("math", "tau") => Some(Value::Num(std::f64::consts::TAU)),
                        ("math", "inf") => Some(Value::Num(f64::INFINITY)),
                        ("string", "ascii_letters") => Some(Value::Str("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ".into())),
                        ("string", "ascii_lowercase") => Some(Value::Str("abcdefghijklmnopqrstuvwxyz".into())),
                        ("string", "ascii_uppercase") => Some(Value::Str("ABCDEFGHIJKLMNOPQRSTUVWXYZ".into())),
                        ("string", "digits") => Some(Value::Str("0123456789".into())),
                        ("sys", "platform") => Some(Value::Str(std::env::consts::OS.into())),
                        ("sys", "version") => Some(Value::Str("Portex 0.15.0".into())),
                        ("sys", "argv") => Some(Value::Array(Rc::new(RefCell::new(std::env::args().map(Value::Str).collect())))),
                        ("os", "path") => Some(Value::Module("os.path".into())),
                        ("os", "name") => Some(Value::Str(std::env::consts::OS.into())),
                        _ => None,
                    };
                    Ok(constant.unwrap_or_else(|| Value::Builtin(name.clone(), attr.clone())))
                }
                other => Err(format!("{} has no attribute '{attr}'", other.display())),
            }
        }
        Expr::Comprehension(body, var, iterable, cond) => {
            let items = match eval(iterable, env)? {
                Value::Array(items) => items.borrow().clone(),
                Value::Str(text) => text.chars().map(|c| Value::Str(c.to_string())).collect(),
                other => return Err(format!("comprehension needs a list, got {}", other.display())),
            };
            let mut out = Vec::new();
            for item in items {
                let child = Env::new(Some(env.clone()));
                child.borrow_mut().vars.insert(var.clone(), item);
                if let Some(cond) = cond {
                    if !eval(cond, &child)?.truthy() {
                        continue;
                    }
                }
                out.push(eval(body, &child)?);
            }
            Ok(Value::Array(Rc::new(RefCell::new(out))))
        }
        Expr::Lambda(params, body) => Ok(Value::Func(
            params.clone(),
            vec![Stmt::Return((**body).clone())],
            env.clone(),
        )),
        Expr::Ternary(value, cond, other) => {
            if eval(cond, env)?.truthy() {
                eval(value, env)
            } else {
                eval(other, env)
            }
        }
        Expr::Slice(target, start, end) => {
            let t = eval(target, env)?;
            let start_i = match start {
                Some(e) => eval(e, env)?.as_num()? as i64,
                None => 0,
            };
            match t {
                Value::Array(items) => {
                    let items = items.borrow();
                    let len = items.len() as i64;
                    let from = if start_i < 0 { (len + start_i).max(0) } else { start_i.min(len) };
                    let to = match end {
                        Some(e) => {
                            let end_i = eval(e, env)?.as_num()? as i64;
                            if end_i < 0 { (len + end_i).max(0) } else { end_i.min(len) }
                        }
                        None => len,
                    };
                    let sliced: Vec<Value> = if from < to {
                        items[from as usize..to as usize].to_vec()
                    } else {
                        Vec::new()
                    };
                    Ok(Value::Array(Rc::new(RefCell::new(sliced))))
                }
                Value::Str(text) => {
                    let chars: Vec<char> = text.chars().collect();
                    let len = chars.len() as i64;
                    let from = if start_i < 0 { (len + start_i).max(0) } else { start_i.min(len) };
                    let to = match end {
                        Some(e) => {
                            let end_i = eval(e, env)?.as_num()? as i64;
                            if end_i < 0 { (len + end_i).max(0) } else { end_i.min(len) }
                        }
                        None => len,
                    };
                    let sliced: String = if from < to {
                        chars[from as usize..to as usize].iter().collect()
                    } else {
                        String::new()
                    };
                    Ok(Value::Str(sliced))
                }
                other => Err(format!("cannot slice {}", other.display())),
            }
        }
        Expr::Call(callee, arg_exprs) => {
            // built-in functions
            if let Expr::Var(name) = callee.as_ref() {
                if Env::get(env, name).is_none() {
                    if (name == "map" || name == "filter") && arg_exprs.len() == 2 {
                        let func = eval(&arg_exprs[0], env)?;
                        let list = eval(&arg_exprs[1], env)?;
                        let items = match list {
                            Value::Array(items) => items.borrow().clone(),
                            _ => return Err(format!("{name}() needs a list")),
                        };
                        let mut out = Vec::new();
                        for item in items {
                            let result = call_value(func.clone(), vec![item.clone()], env)?;
                            if name == "map" {
                                out.push(result);
                            } else if result.truthy() {
                                out.push(item);
                            }
                        }
                        return Ok(Value::Array(Rc::new(RefCell::new(out))));
                    }
                    if name == "push" && arg_exprs.len() == 2 {
                        let target = eval(&arg_exprs[0], env)?;
                        let value = eval(&arg_exprs[1], env)?;
                        return match target {
                            Value::Array(items) => {
                                items.borrow_mut().push(value);
                                Ok(Value::Nil)
                            }
                            other => Err(format!("push() needs an array, got {}", other.display())),
                        };
                    }
                    let mut args = Vec::new();
                    for a in arg_exprs {
                        args.push(eval(a, env)?);
                    }
                    if let Some(Value::Builtin(module, func)) = Env::get(env, name) {
                        return call_module(&module, &func, args);
                    }
                    return builtin(name, args);
                }
            }
            let func = eval(callee, env)?;
            let mut args = Vec::new();
            for a in arg_exprs {
                args.push(eval(a, env)?);
            }
            match func {
                Value::Class(class_name, methods) => {
                    let fields = Rc::new(RefCell::new(HashMap::new()));
                    let object = Value::Object(class_name.clone(), fields, methods.clone());
                    for stmt in &methods {
                        if let Stmt::FnDecl(mname, params, body) = stmt {
                            if mname == "__init__" {
                                let local = Env::new(Some(env.clone()));
                                if let Some(first) = params.first() {
                                    local.borrow_mut().vars.insert(first.clone(), object.clone());
                                }
                                for (param, arg) in params.iter().skip(1).zip(args.iter()) {
                                    local.borrow_mut().vars.insert(param.clone(), arg.clone());
                                }
                                exec_block(body, &local)?;
                            }
                        }
                    }
                    Ok(object)
                }
                Value::Func(params, body, closure) => {
                    if params.len() != args.len() {
                        return Err(format!(
                            "function expects {} arguments, got {}",
                            params.len(),
                            args.len()
                        ));
                    }
                    let local = Env::new(Some(closure));
                    for (param, arg) in params.iter().zip(args) {
                        local.borrow_mut().vars.insert(param.clone(), arg);
                    }
                    match exec_block(&body, &local)? {
                        Flow::Return(v) => Ok(v),
                        Flow::Yielded(values) => Ok(Value::Array(Rc::new(RefCell::new(values)))),
                        _ => Ok(Value::Nil),
                    }
                }
                Value::Builtin(module, func) => call_module(&module, &func, args),
                other => Err(format!("{} is not a function", other.display())),
            }
        }
    }
}

fn call_method(target: Value, method: &str, args: Vec<Value>) -> Result<Value, String> {
    match (&target, method) {
        (Value::Array(items), "append") => {
            let v = args.into_iter().next().ok_or("append() needs a value")?;
            items.borrow_mut().push(v);
            Ok(Value::Nil)
        }
        (Value::Array(items), "pop") => Ok(items.borrow_mut().pop().unwrap_or(Value::Nil)),
        (Value::Str(text), "upper") => Ok(Value::Str(text.to_uppercase())),
        (Value::Str(text), "lower") => Ok(Value::Str(text.to_lowercase())),
        (Value::Str(text), "strip") => Ok(Value::Str(text.trim().to_string())),
        (Value::Str(text), "split") => {
            let sep = args.first().map(|a| a.display()).unwrap_or_else(|| " ".into());
            let parts: Vec<Value> = text.split(&sep).map(|s| Value::Str(s.to_string())).collect();
            Ok(Value::Array(Rc::new(RefCell::new(parts))))
        }
        (Value::Str(text), "replace") => {
            if args.len() != 2 {
                return Err("replace(old, new) needs 2 arguments".into());
            }
            Ok(Value::Str(text.replace(&args[0].display(), &args[1].display())))
        }
        (Value::Dict(pairs), "keys") => {
            let keys: Vec<Value> = pairs.borrow().iter().map(|(k, _)| Value::Str(k.clone())).collect();
            Ok(Value::Array(Rc::new(RefCell::new(keys))))
        }
        (Value::Dict(pairs), "values") => {
            let values: Vec<Value> = pairs.borrow().iter().map(|(_, v)| v.clone()).collect();
            Ok(Value::Array(Rc::new(RefCell::new(values))))
        }
        (Value::Dict(pairs), "get") => {
            let key = args.first().map(|a| a.display()).unwrap_or_default();
            Ok(pairs
                .borrow()
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.clone())
                .unwrap_or(Value::Nil))
        }
        (Value::Str(sep), "join") => match args.first() {
            Some(Value::Array(items)) => {
                let parts: Vec<String> = items.borrow().iter().map(|v| v.display()).collect();
                Ok(Value::Str(parts.join(sep)))
            }
            _ => Err("join() needs a list".into()),
        },
        (Value::Str(template), "format") => {
            let mut result = template.clone();
            for arg in &args {
                result = result.replacen("{}", &arg.display(), 1);
            }
            Ok(Value::Str(result))
        }
        (Value::Str(text), "startswith") => {
            Ok(Value::Bool(text.starts_with(&str_arg(&args, 0))))
        }
        (Value::Str(text), "endswith") => Ok(Value::Bool(text.ends_with(&str_arg(&args, 0)))),
        (Value::Str(text), "find") => Ok(Value::Num(
            text.find(&str_arg(&args, 0)).map(|i| i as f64).unwrap_or(-1.0),
        )),
        (Value::Str(text), "count") => Ok(Value::Num(
            text.matches(&str_arg(&args, 0)).count() as f64,
        )),
        (Value::Str(text), "title") => Ok(Value::Str(
            text.split_whitespace()
                .map(|w| {
                    let mut chars = w.chars();
                    match chars.next() {
                        Some(first) => {
                            first.to_uppercase().collect::<String>()
                                + &chars.as_str().to_lowercase()
                        }
                        None => String::new(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" "),
        )),
        (Value::Str(text), "capitalize") => {
            let mut chars = text.chars();
            Ok(Value::Str(match chars.next() {
                Some(first) => {
                    first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase()
                }
                None => String::new(),
            }))
        }
        (Value::Str(text), "isdigit") => {
            Ok(Value::Bool(!text.is_empty() && text.chars().all(|c| c.is_ascii_digit())))
        }
        (Value::Str(text), "isalpha") => {
            Ok(Value::Bool(!text.is_empty() && text.chars().all(|c| c.is_alphabetic())))
        }
        (Value::Str(text), "zfill") => {
            let width = num_arg(&args, 0) as usize;
            Ok(Value::Str(format!("{text:0>width$}")))
        }
        (Value::Str(text), "center") => {
            let width = num_arg(&args, 0) as usize;
            Ok(Value::Str(format!("{text:^width$}")))
        }
        (Value::Array(items), "insert") => {
            let index = (num_arg(&args, 0) as usize).min(items.borrow().len());
            items
                .borrow_mut()
                .insert(index, args.get(1).cloned().unwrap_or(Value::Nil));
            Ok(Value::Nil)
        }
        (Value::Array(items), "remove") => {
            let target = str_arg(&args, 0);
            let mut borrowed = items.borrow_mut();
            if let Some(pos) = borrowed.iter().position(|v| v.display() == target) {
                borrowed.remove(pos);
            }
            Ok(Value::Nil)
        }
        (Value::Array(items), "index") => {
            let target = str_arg(&args, 0);
            Ok(Value::Num(
                items
                    .borrow()
                    .iter()
                    .position(|v| v.display() == target)
                    .map(|i| i as f64)
                    .unwrap_or(-1.0),
            ))
        }
        (Value::Array(items), "count") => {
            let target = str_arg(&args, 0);
            Ok(Value::Num(
                items.borrow().iter().filter(|v| v.display() == target).count() as f64,
            ))
        }
        (Value::Array(items), "sort") => {
            items.borrow_mut().sort_by(|a, b| {
                a.as_num()
                    .unwrap_or(0.0)
                    .partial_cmp(&b.as_num().unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.display().cmp(&b.display()))
            });
            Ok(Value::Nil)
        }
        (Value::Array(items), "reverse") => {
            items.borrow_mut().reverse();
            Ok(Value::Nil)
        }
        (Value::Array(items), "extend") => {
            let extra = list_arg(&args, 0);
            items.borrow_mut().extend(extra);
            Ok(Value::Nil)
        }
        (Value::Array(items), "copy") => Ok(arr(items.borrow().clone())),
        (Value::Array(items), "clear") => {
            items.borrow_mut().clear();
            Ok(Value::Nil)
        }
        (Value::Dict(pairs), "items") => Ok(arr(
            pairs
                .borrow()
                .iter()
                .map(|(k, v)| arr(vec![Value::Str(k.clone()), v.clone()]))
                .collect(),
        )),
        (Value::Dict(pairs), "update") => {
            if let Some(Value::Dict(other)) = args.first() {
                for (k, v) in other.borrow().iter() {
                    let mut borrowed = pairs.borrow_mut();
                    if let Some((_, existing)) = borrowed.iter_mut().find(|(key, _)| key == k) {
                        *existing = v.clone();
                    } else {
                        borrowed.push((k.clone(), v.clone()));
                    }
                }
            }
            Ok(Value::Nil)
        }
        (Value::Dict(pairs), "pop") => {
            let key = str_arg(&args, 0);
            let mut borrowed = pairs.borrow_mut();
            if let Some(pos) = borrowed.iter().position(|(k, _)| *k == key) {
                Ok(borrowed.remove(pos).1)
            } else {
                Ok(args.get(1).cloned().unwrap_or(Value::Nil))
            }
        }
        (Value::Dict(pairs), "copy") => {
            Ok(Value::Dict(Rc::new(RefCell::new(pairs.borrow().clone()))))
        }
        (Value::File(path, _), "read_text") => std::fs::read_to_string(path)
            .map(Value::Str)
            .map_err(|e| format!("cannot read {path}: {e}")),
        (Value::File(path, _), "write_text") => {
            std::fs::write(path, str_arg(&args, 0))
                .map_err(|e| format!("cannot write {path}: {e}"))?;
            Ok(Value::Nil)
        }
        (Value::File(path, _), "exists") => {
            Ok(Value::Bool(std::path::Path::new(path).exists()))
        }
        (Value::File(path, _), "read") => std::fs::read_to_string(path)
            .map(Value::Str)
            .map_err(|e| format!("cannot read {path}: {e}")),
        (Value::File(path, _), "write") => {
            let text = args.first().map(|a| a.display()).unwrap_or_default();
            std::fs::write(path, text).map_err(|e| format!("cannot write {path}: {e}"))?;
            Ok(Value::Nil)
        }
        (Value::File(_, _), "close") => Ok(Value::Nil),
        _ => Err(format!("{} has no method '{method}'", target.display())),
    }
}


fn num_arg(args: &[Value], i: usize) -> f64 {
    args.get(i).and_then(|a| a.as_num().ok()).unwrap_or(0.0)
}
fn list_arg(args: &[Value], i: usize) -> Vec<Value> {
    match args.get(i) {
        Some(Value::Array(items)) => items.borrow().clone(),
        Some(Value::Str(text)) => text.chars().map(|c| Value::Str(c.to_string())).collect(),
        _ => Vec::new(),
    }
}
fn str_arg(args: &[Value], i: usize) -> String {
    args.get(i).map(|a| a.display()).unwrap_or_default()
}
fn arr(values: Vec<Value>) -> Value {
    Value::Array(Rc::new(RefCell::new(values)))
}
fn json_escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}
fn to_json(value: &Value) -> String {
    match value {
        Value::Nil => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Num(n) => value.display(),
        Value::Str(text) => format!("\"{}\"", json_escape(text)),
        Value::Array(items) => format!(
            "[{}]",
            items.borrow().iter().map(to_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Dict(pairs) => format!(
            "{{{}}}",
            pairs
                .borrow()
                .iter()
                .map(|(k, v)| format!("\"{}\": {}", json_escape(k), to_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => format!("\"{}\"", json_escape(&other.display())),
    }
}
fn parse_json(text: &str) -> Result<Value, String> {
    let chars: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    fn skip(chars: &[char], pos: &mut usize) {
        while *pos < chars.len() && chars[*pos].is_whitespace() {
            *pos += 1;
        }
    }
    fn parse(chars: &[char], pos: &mut usize) -> Result<Value, String> {
        skip(chars, pos);
        match chars.get(*pos) {
            Some('{') => {
                *pos += 1;
                let mut pairs = Vec::new();
                loop {
                    skip(chars, pos);
                    if chars.get(*pos) == Some(&'}') {
                        *pos += 1;
                        break;
                    }
                    let key = match parse(chars, pos)? {
                        Value::Str(s) => s,
                        _ => return Err("json key must be a string".into()),
                    };
                    skip(chars, pos);
                    if chars.get(*pos) != Some(&':') {
                        return Err("expected ':' in json".into());
                    }
                    *pos += 1;
                    let value = parse(chars, pos)?;
                    pairs.push((key, value));
                    skip(chars, pos);
                    if chars.get(*pos) == Some(&',') {
                        *pos += 1;
                    }
                }
                Ok(Value::Dict(Rc::new(RefCell::new(pairs))))
            }
            Some('[') => {
                *pos += 1;
                let mut items = Vec::new();
                loop {
                    skip(chars, pos);
                    if chars.get(*pos) == Some(&']') {
                        *pos += 1;
                        break;
                    }
                    items.push(parse(chars, pos)?);
                    skip(chars, pos);
                    if chars.get(*pos) == Some(&',') {
                        *pos += 1;
                    }
                }
                Ok(Value::Array(Rc::new(RefCell::new(items))))
            }
            Some('"') => {
                *pos += 1;
                let mut out = String::new();
                while *pos < chars.len() && chars[*pos] != '"' {
                    if chars[*pos] == '\\' && *pos + 1 < chars.len() {
                        *pos += 1;
                        out.push(match chars[*pos] {
                            'n' => '\n',
                            't' => '\t',
                            other => other,
                        });
                    } else {
                        out.push(chars[*pos]);
                    }
                    *pos += 1;
                }
                *pos += 1;
                Ok(Value::Str(out))
            }
            Some(_) => {
                let start = *pos;
                while *pos < chars.len()
                    && !matches!(chars[*pos], ',' | ']' | '}' | ' ' | '\n' | '\t')
                {
                    *pos += 1;
                }
                let word: String = chars[start..*pos].iter().collect();
                match word.as_str() {
                    "true" => Ok(Value::Bool(true)),
                    "false" => Ok(Value::Bool(false)),
                    "null" => Ok(Value::Nil),
                    _ => word
                        .parse::<f64>()
                        .map(Value::Num)
                        .map_err(|_| format!("invalid json value '{word}'")),
                }
            }
            None => Err("empty json".into()),
        }
    }
    parse(&chars, &mut pos)
}
const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
fn b64_encode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        out.push(B64[(b[0] >> 2) as usize] as char);
        out.push(B64[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64[(b[2] & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}
fn b64_decode(text: &str) -> String {
    let mut vals = Vec::new();
    for c in text.bytes() {
        if c == b'=' {
            break;
        }
        if let Some(v) = B64.iter().position(|&x| x == c) {
            vals.push(v as u8);
        }
    }
    let mut bytes = Vec::new();
    for chunk in vals.chunks(4) {
        if chunk.len() >= 2 {
            bytes.push((chunk[0] << 2) | (chunk[1] >> 4));
        }
        if chunk.len() >= 3 {
            bytes.push(((chunk[1] & 15) << 4) | (chunk[2] >> 2));
        }
        if chunk.len() >= 4 {
            bytes.push(((chunk[2] & 3) << 6) | chunk[3]);
        }
    }
    String::from_utf8_lossy(&bytes).to_string()
}
fn now_string() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = secs / 86400;
    let (mut y, mut rem) = (1970i64, days as i64);
    loop {
        let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
        let year_days = if leap { 366 } else { 365 };
        if rem < year_days {
            break;
        }
        rem -= year_days;
        y += 1;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let months = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut m = 0usize;
    while rem >= months[m] {
        rem -= months[m];
        m += 1;
    }
    let day_secs = secs % 86400;
    format!(
        "{y:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        m + 1,
        rem + 1,
        day_secs / 3600,
        (day_secs % 3600) / 60,
        day_secs % 60
    )
}

fn to_matrix(v: &Value) -> Result<ai::Matrix, String> {
    match v {
        Value::Array(rows) => rows.borrow().iter().map(|row| match row {
            Value::Array(cells) => cells.borrow().iter().map(|c| c.as_num()).collect(),
            Value::Num(n) => Ok(vec![*n]),
            other => Err(format!("tensor rows must be lists of numbers, got {}", other.display())),
        }).collect(),
        other => Err(format!("expected a tensor (list of lists), got {}", other.display())),
    }
}
fn from_matrix(m: ai::Matrix) -> Value {
    Value::Array(Rc::new(RefCell::new(m.into_iter().map(|row| {
        Value::Array(Rc::new(RefCell::new(row.into_iter().map(Value::Num).collect())))
    }).collect())))
}
fn num_list(v: &Value) -> Vec<f64> {
    match v { Value::Array(items) => items.borrow().iter().filter_map(|i| i.as_num().ok()).collect(), _ => Vec::new() }
}

fn to_nd(v: &Value) -> Result<ai::TensorND, String> {
    fn shape_of(v: &Value) -> Vec<usize> {
        match v {
            Value::Array(items) => {
                let items = items.borrow();
                let mut shape = vec![items.len()];
                if let Some(first) = items.first() {
                    shape.extend(shape_of(first));
                }
                shape
            }
            _ => Vec::new(),
        }
    }
    fn flatten(v: &Value, out: &mut Vec<f64>) -> Result<(), String> {
        match v {
            Value::Array(items) => {
                for item in items.borrow().iter() { flatten(item, out)?; }
                Ok(())
            }
            other => { out.push(other.as_num()?); Ok(()) }
        }
    }
    let mut data = Vec::new();
    flatten(v, &mut data)?;
    ai::TensorND::new(shape_of(v), data)
}
fn from_nd(t: &ai::TensorND) -> Value {
    fn build(shape: &[usize], data: &[f64]) -> Value {
        if shape.len() <= 1 {
            return Value::Array(Rc::new(RefCell::new(data.iter().map(|v| Value::Num(*v)).collect())));
        }
        let chunk: usize = shape[1..].iter().product();
        Value::Array(Rc::new(RefCell::new(
            (0..shape[0]).map(|i| build(&shape[1..], &data[i * chunk..(i + 1) * chunk])).collect(),
        )))
    }
    build(&t.shape, &t.data)
}

fn call_module(module: &str, method: &str, args: Vec<Value>) -> Result<Value, String> {
    match (module, method) {
        ("math", "sqrt") => Ok(Value::Num(args.first().map(|a| a.as_num()).transpose()?.unwrap_or(0.0).sqrt())),
        ("math", "floor") => Ok(Value::Num(args.first().map(|a| a.as_num()).transpose()?.unwrap_or(0.0).floor())),
        ("math", "ceil") => Ok(Value::Num(args.first().map(|a| a.as_num()).transpose()?.unwrap_or(0.0).ceil())),
        ("math", "pow") => Ok(Value::Num(
            args.first().map(|a| a.as_num()).transpose()?.unwrap_or(0.0)
                .powf(args.get(1).map(|a| a.as_num()).transpose()?.unwrap_or(0.0)),
        )),
        ("random", "randint") => {
            let lo = args.first().map(|a| a.as_num()).transpose()?.unwrap_or(0.0) as i64;
            let hi = args.get(1).map(|a| a.as_num()).transpose()?.unwrap_or(100.0) as i64;
            let seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42);
            let span = (hi - lo + 1).max(1) as u64;
            Ok(Value::Num((lo + (seed % span) as i64) as f64))
        }
        ("random", "choice") => match args.first() {
            Some(Value::Array(items)) => {
                let items = items.borrow();
                if items.is_empty() {
                    Err("choice() from empty list".into())
                } else {
                    let seed = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos() as usize)
                        .unwrap_or(0);
                    Ok(items[seed % items.len()].clone())
                }
            }
            _ => Err("choice() needs a list".into()),
        },
        ("time", "sleep") => {
            let secs = args.first().map(|a| a.as_num()).transpose()?.unwrap_or(0.0);
            std::thread::sleep(std::time::Duration::from_secs_f64(secs.max(0.0)));
            Ok(Value::Nil)
        }
        ("time", "time") => Ok(Value::Num(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0),
        )),

        ("math", "sin") => Ok(Value::Num(num_arg(&args, 0).sin())),
        ("math", "cos") => Ok(Value::Num(num_arg(&args, 0).cos())),
        ("math", "tan") => Ok(Value::Num(num_arg(&args, 0).tan())),
        ("math", "asin") => Ok(Value::Num(num_arg(&args, 0).asin())),
        ("math", "acos") => Ok(Value::Num(num_arg(&args, 0).acos())),
        ("math", "atan") => Ok(Value::Num(num_arg(&args, 0).atan())),
        ("math", "log") => Ok(Value::Num(num_arg(&args, 0).ln())),
        ("math", "log10") => Ok(Value::Num(num_arg(&args, 0).log10())),
        ("math", "log2") => Ok(Value::Num(num_arg(&args, 0).log2())),
        ("math", "exp") => Ok(Value::Num(num_arg(&args, 0).exp())),
        ("math", "degrees") => Ok(Value::Num(num_arg(&args, 0).to_degrees())),
        ("math", "radians") => Ok(Value::Num(num_arg(&args, 0).to_radians())),
        ("math", "fabs") => Ok(Value::Num(num_arg(&args, 0).abs())),
        ("math", "trunc") => Ok(Value::Num(num_arg(&args, 0).trunc())),
        ("math", "hypot") => Ok(Value::Num(num_arg(&args, 0).hypot(num_arg(&args, 1)))),
        ("math", "isqrt") => Ok(Value::Num(num_arg(&args, 0).sqrt().floor())),
        ("math", "factorial") => {
            let n = num_arg(&args, 0) as u64;
            Ok(Value::Num((1..=n).product::<u64>() as f64))
        }
        ("math", "gcd") => {
            let (mut a, mut b) = (num_arg(&args, 0) as i64, num_arg(&args, 1) as i64);
            while b != 0 {
                let t = b;
                b = a % b;
                a = t;
            }
            Ok(Value::Num(a.abs() as f64))
        }
        ("math", "lcm") => {
            let (a, b) = (num_arg(&args, 0) as i64, num_arg(&args, 1) as i64);
            let (mut x, mut y) = (a, b);
            while y != 0 {
                let t = y;
                y = x % y;
                x = t;
            }
            Ok(Value::Num(if x == 0 { 0.0 } else { (a * b / x).abs() as f64 }))
        }
        ("random", "random") => {
            let seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42);
            Ok(Value::Num((seed % 1_000_000) as f64 / 1_000_000.0))
        }
        ("random", "uniform") => {
            let seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42);
            let frac = (seed % 1_000_000) as f64 / 1_000_000.0;
            Ok(Value::Num(num_arg(&args, 0) + frac * (num_arg(&args, 1) - num_arg(&args, 0))))
        }
        ("random", "shuffle") => {
            let mut items = list_arg(&args, 0);
            let seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as usize)
                .unwrap_or(42);
            for i in (1..items.len()).rev() {
                let j = (seed + i * 2654435761) % (i + 1);
                items.swap(i, j);
            }
            Ok(arr(items))
        }
        ("random", "sample") => {
            let items = list_arg(&args, 0);
            let k = (num_arg(&args, 1) as usize).min(items.len());
            Ok(arr(items.into_iter().take(k).collect()))
        }
        ("random", "seed") => Ok(Value::Nil),
        ("datetime", "now") | ("datetime", "today") => Ok(Value::Str(now_string())),
        ("time", "strftime") | ("time", "ctime") => Ok(Value::Str(now_string())),
        ("collections", "Counter") => {
            let mut pairs: Vec<(String, Value)> = Vec::new();
            for item in list_arg(&args, 0) {
                let key = item.display();
                if let Some((_, count)) = pairs.iter_mut().find(|(k, _)| *k == key) {
                    if let Value::Num(n) = count {
                        *n += 1.0;
                    }
                } else {
                    pairs.push((key, Value::Num(1.0)));
                }
            }
            Ok(Value::Dict(Rc::new(RefCell::new(pairs))))
        }
        ("itertools", "chain") => {
            let mut out = Vec::new();
            for i in 0..args.len() {
                out.extend(list_arg(&args, i));
            }
            Ok(arr(out))
        }
        ("itertools", "repeat") => Ok(arr(vec![
            args.first().cloned().unwrap_or(Value::Nil);
            num_arg(&args, 1) as usize
        ])),
        ("itertools", "combinations") => {
            let items = list_arg(&args, 0);
            let mut out = Vec::new();
            for i in 0..items.len() {
                for j in (i + 1)..items.len() {
                    out.push(arr(vec![items[i].clone(), items[j].clone()]));
                }
            }
            Ok(arr(out))
        }
        ("itertools", "permutations") => {
            let items = list_arg(&args, 0);
            let mut out = Vec::new();
            for i in 0..items.len() {
                for j in 0..items.len() {
                    if i != j {
                        out.push(arr(vec![items[i].clone(), items[j].clone()]));
                    }
                }
            }
            Ok(arr(out))
        }
        ("re", "search") | ("re", "match") => Ok(Value::Bool(
            str_arg(&args, 1).contains(&str_arg(&args, 0)),
        )),
        ("re", "findall") => {
            let pattern = str_arg(&args, 0);
            let text = str_arg(&args, 1);
            let count = if pattern.is_empty() {
                0
            } else {
                text.matches(&pattern).count()
            };
            Ok(arr(vec![Value::Str(pattern); count]))
        }
        ("re", "sub") => Ok(Value::Str(
            str_arg(&args, 2).replace(&str_arg(&args, 0), &str_arg(&args, 1)),
        )),
        ("re", "split") => Ok(arr(
            str_arg(&args, 1)
                .split(&str_arg(&args, 0))
                .map(|s| Value::Str(s.to_string()))
                .collect(),
        )),
        ("base64", "b64encode") | ("base64", "encode") => {
            Ok(Value::Str(b64_encode(&str_arg(&args, 0))))
        }
        ("base64", "b64decode") | ("base64", "decode") => {
            Ok(Value::Str(b64_decode(&str_arg(&args, 0))))
        }
        ("hashlib", "sha256") | ("hashlib", "md5") => {
            // Simple FNV-1a fingerprint (not cryptographic) until real SHA-256 lands.
            let mut hash: u64 = 0xcbf29ce484222325;
            for byte in str_arg(&args, 0).bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            Ok(Value::Str(format!("{hash:016x}")))
        }
        ("csv", "parse") | ("csv", "reader") => Ok(arr(
            str_arg(&args, 0)
                .lines()
                .map(|line| {
                    arr(line
                        .split(',')
                        .map(|cell| Value::Str(cell.trim().to_string()))
                        .collect())
                })
                .collect(),
        )),
        ("statistics", "mean") => {
            let items = list_arg(&args, 0);
            let sum: f64 = items.iter().map(|v| v.as_num().unwrap_or(0.0)).sum();
            Ok(Value::Num(if items.is_empty() {
                0.0
            } else {
                sum / items.len() as f64
            }))
        }
        ("statistics", "median") => {
            let mut nums: Vec<f64> = list_arg(&args, 0)
                .iter()
                .map(|v| v.as_num().unwrap_or(0.0))
                .collect();
            nums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            Ok(Value::Num(if nums.is_empty() {
                0.0
            } else if nums.len() % 2 == 1 {
                nums[nums.len() / 2]
            } else {
                (nums[nums.len() / 2 - 1] + nums[nums.len() / 2]) / 2.0
            }))
        }
        ("statistics", "mode") => {
            let items = list_arg(&args, 0);
            let mut best = Value::Nil;
            let mut best_count = 0usize;
            for item in &items {
                let count = items.iter().filter(|v| v.display() == item.display()).count();
                if count > best_count {
                    best_count = count;
                    best = item.clone();
                }
            }
            Ok(best)
        }
        ("statistics", "stdev") | ("statistics", "variance") => {
            let nums: Vec<f64> = list_arg(&args, 0)
                .iter()
                .map(|v| v.as_num().unwrap_or(0.0))
                .collect();
            let mean = if nums.is_empty() {
                0.0
            } else {
                nums.iter().sum::<f64>() / nums.len() as f64
            };
            let variance = if nums.is_empty() {
                0.0
            } else {
                nums.iter().map(|n| (n - mean).powi(2)).sum::<f64>() / nums.len() as f64
            };
            Ok(Value::Num(if method == "stdev" {
                variance.sqrt()
            } else {
                variance
            }))
        }
        ("os", "getenv") => Ok(Value::Str(
            std::env::var(str_arg(&args, 0)).unwrap_or_default(),
        )),
        ("os", "mkdir") => {
            std::fs::create_dir_all(str_arg(&args, 0))
                .map_err(|e| format!("mkdir failed: {e}"))?;
            Ok(Value::Nil)
        }
        ("os", "remove") => {
            std::fs::remove_file(str_arg(&args, 0))
                .map_err(|e| format!("remove failed: {e}"))?;
            Ok(Value::Nil)
        }
        ("os.path", "exists") => Ok(Value::Bool(
            std::path::Path::new(&str_arg(&args, 0)).exists(),
        )),
        ("os.path", "join") => Ok(Value::Str(
            args.iter()
                .map(|a| a.display())
                .collect::<Vec<_>>()
                .join("/"),
        )),
        ("os.path", "basename") => Ok(Value::Str(
            std::path::Path::new(&str_arg(&args, 0))
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default(),
        )),
        ("os.path", "dirname") => Ok(Value::Str(
            std::path::Path::new(&str_arg(&args, 0))
                .parent()
                .map(|s| s.display().to_string())
                .unwrap_or_default(),
        )),
        ("sys", "exit") => std::process::exit(num_arg(&args, 0) as i32),
        ("requests", "get") => {
            let url = str_arg(&args, 0);
            let output = std::process::Command::new("curl")
                .args(["-sL", "--max-time", "20", &url])
                .output()
                .map_err(|e| format!("request failed: {e}"))?;
            Ok(Value::Str(String::from_utf8_lossy(&output.stdout).to_string()))
        }
        ("pathlib", "Path") => Ok(Value::File(str_arg(&args, 0), "path".into())),
        ("json", "loads") => parse_json(&str_arg(&args, 0)),
        ("json", "dumps") => Ok(Value::Str(
            args.first().map(to_json).unwrap_or_default(),
        )),
        ("os", "getcwd") => Ok(Value::Str(
            std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
        )),
        ("os", "listdir") => {
            let path = args.first().map(|a| a.display()).unwrap_or_else(|| ".".into());
            let entries: Vec<Value> = std::fs::read_dir(&path)
                .map_err(|e| format!("cannot list {path}: {e}"))?
                .filter_map(|e| e.ok())
                .map(|e| Value::Str(e.file_name().to_string_lossy().to_string()))
                .collect();
            Ok(Value::Array(Rc::new(RefCell::new(entries))))
        }

        ("ai", "matmul") => Ok(from_matrix(ai::matmul(&to_matrix(&args[0])?, &to_matrix(&args[1])?)?)),
        ("ai", "transpose") => Ok(from_matrix(ai::transpose(&to_matrix(&args[0])?))),
        ("ai", "add") => Ok(from_matrix(ai::add(&to_matrix(&args[0])?, &to_matrix(&args[1])?)?)),
        ("ai", "scale") => Ok(from_matrix(ai::scale(&to_matrix(&args[0])?, num_arg(&args, 1)))),
        ("ai", "relu") => Ok(from_matrix(ai::relu(&to_matrix(&args[0])?))),
        ("ai", "sigmoid") => Ok(from_matrix(ai::sigmoid(&to_matrix(&args[0])?))),
        ("ai", "tanh") => Ok(from_matrix(ai::tanh_mat(&to_matrix(&args[0])?))),
        ("ai", "softmax") => Ok(from_matrix(ai::softmax_rows(&to_matrix(&args[0])?))),
        ("ai", "linear") => Ok(from_matrix(ai::linear(&to_matrix(&args[0])?, &to_matrix(&args[1])?, &num_list(&args[2]))?)),
        ("ai", "attention") => Ok(from_matrix(ai::attention(&to_matrix(&args[0])?, &to_matrix(&args[1])?, &to_matrix(&args[2])?)?)),
        ("ai", "mse") => Ok(Value::Num(ai::mse(&to_matrix(&args[0])?, &to_matrix(&args[1])?))),
        ("ai", "autograd") => { let (f, d) = ai::autograd_demo(num_arg(&args, 0)); Ok(Value::Array(Rc::new(RefCell::new(vec![Value::Num(f), Value::Num(d)])))) }
        ("ai", "tokenize") => Ok(Value::Array(Rc::new(RefCell::new(ai::word_tokenize(&str_arg(&args, 0)).into_iter().map(Value::Str).collect())))),
        ("ai", "large_vocab") => Ok(Value::Array(Rc::new(RefCell::new(ai::large_char_vocab().into_iter().map(|c| Value::Str(c.to_string())).collect())))),
        ("ai", "vocab") => Ok(Value::Array(Rc::new(RefCell::new(ai::char_vocab(&str_arg(&args, 0)).into_iter().map(|c| Value::Str(c.to_string())).collect())))),
        ("ai", "encode") => { let vocab = ai::char_vocab(&str_arg(&args, 1)); Ok(Value::Array(Rc::new(RefCell::new(ai::encode(&str_arg(&args, 0), &vocab).into_iter().map(Value::Num).collect())))) }
        ("ai", "decode") => { let vocab = ai::char_vocab(&str_arg(&args, 1)); Ok(Value::Str(ai::decode(&num_list(&args[0]), &vocab))) }
        ("ai", "train_transformer") => { let cfg = ai::TransformerConfig { emb_dim: if args.len() > 2 { num_arg(&args, 2) as usize } else { 32 }, heads: if args.len() > 3 { num_arg(&args, 3) as usize } else { 4 }, layers: if args.len() > 4 { num_arg(&args, 4) as usize } else { 2 }, context: if args.len() > 5 { num_arg(&args, 5) as usize } else { 16 } }; let (id, params, loss) = ai::train_transformer_config(&str_arg(&args, 0), num_arg(&args, 1) as usize, cfg); Ok(Value::Array(Rc::new(RefCell::new(vec![Value::Num(id as f64), Value::Num(params as f64), Value::Num(loss)])))) }
        ("ai", "generate") => Ok(Value::Str(ai::generate(num_arg(&args, 0) as usize, &str_arg(&args, 1), num_arg(&args, 2) as usize, if args.len() > 3 { num_arg(&args, 3) } else { 0.8 })?)),
        ("ai", "model_info") => { let (params, loss, vocab, emb, heads, layers, ctx) = ai::model_info(num_arg(&args, 0) as usize)?; Ok(Value::Array(Rc::new(RefCell::new(vec![Value::Num(params as f64), Value::Num(loss), Value::Num(vocab as f64), Value::Num(emb as f64), Value::Num(heads as f64), Value::Num(layers as f64), Value::Num(ctx as f64)])))) }

        ("ai", "load_dataset") => Ok(Value::Str(ai::load_dataset(&str_arg(&args, 0))?)),
        ("ai", "clean_text") => Ok(Value::Str(ai::clean_text(&str_arg(&args, 0)))),
        ("ai", "dataset_stats") => { let (c, w, l, u) = ai::dataset_stats(&str_arg(&args, 0)); Ok(Value::Array(Rc::new(RefCell::new(vec![Value::Num(c as f64), Value::Num(w as f64), Value::Num(l as f64), Value::Num(u as f64)])))) }
        ("ai", "split_dataset") => { let (train, test) = ai::split_dataset(&str_arg(&args, 0), num_arg(&args, 1)); Ok(Value::Array(Rc::new(RefCell::new(vec![Value::Str(train), Value::Str(test)])))) }
        ("ai", "batches") => Ok(Value::Array(Rc::new(RefCell::new(ai::batches(&str_arg(&args, 0), num_arg(&args, 1) as usize).into_iter().map(Value::Str).collect())))),
        ("ai", "save_model") => Ok(Value::Num(ai::save_model(num_arg(&args, 0) as usize, &str_arg(&args, 1))? as f64)),
        ("ai", "load_model") => Ok(Value::Num(ai::load_model(&str_arg(&args, 0))? as f64)),
        ("ai", "train_distributed") => { let cfg = ai::TransformerConfig { emb_dim: if args.len() > 3 { num_arg(&args, 3) as usize } else { 32 }, heads: if args.len() > 4 { num_arg(&args, 4) as usize } else { 4 }, layers: if args.len() > 5 { num_arg(&args, 5) as usize } else { 2 }, context: if args.len() > 6 { num_arg(&args, 6) as usize } else { 16 } }; let (id, params, loss) = ai::train_distributed(&str_arg(&args, 0), num_arg(&args, 1) as usize, num_arg(&args, 2) as usize, cfg); Ok(Value::Array(Rc::new(RefCell::new(vec![Value::Num(id as f64), Value::Num(params as f64), Value::Num(loss)])))) }

        ("ai", "broadcast_add") => Ok(from_nd(&ai::broadcast_op(&to_nd(&args[0])?, &to_nd(&args[1])?, "add")?)),
        ("ai", "broadcast_mul") => Ok(from_nd(&ai::broadcast_op(&to_nd(&args[0])?, &to_nd(&args[1])?, "mul")?)),
        ("ai", "batch_matmul") => Ok(from_nd(&ai::batch_matmul(&to_nd(&args[0])?, &to_nd(&args[1])?)?)),
        ("ai", "shape") => Ok(Value::Array(Rc::new(RefCell::new(to_nd(&args[0])?.shape.into_iter().map(|n| Value::Num(n as f64)).collect())))),
        ("ai", "softmax_nd") => Ok(from_nd(&ai::softmax_nd(&to_nd(&args[0])?))),

        ("ai", "gradient_matmul") => { let (ga, gb) = ai::gradient_matmul(&to_matrix(&args[0])?, &to_matrix(&args[1])?)?; Ok(Value::Array(Rc::new(RefCell::new(vec![from_matrix(ga), from_matrix(gb)])))) }
        ("ai", "gradient_relu") => Ok(from_matrix(ai::gradient_relu(&to_matrix(&args[0])?))),
        ("ai", "gradient_softmax") => Ok(from_matrix(ai::gradient_softmax(&to_matrix(&args[0])?, &to_matrix(&args[1])?))),
        ("ai", "gradient_linear") => { let (gx, gw, gb) = ai::gradient_linear(&to_matrix(&args[0])?, &to_matrix(&args[1])?, &num_list(&args[2])); Ok(Value::Array(Rc::new(RefCell::new(vec![from_matrix(gx), from_matrix(gw), from_matrix(gb)])))) }

        ("ai", "clip_gradients") => Ok(from_matrix(ai::clip_gradients(&to_matrix(&args[0])?, num_arg(&args, 1)))),
        ("ai", "gradient_check") => Ok(Value::Num(ai::gradient_check(&to_matrix(&args[0])?, &to_matrix(&args[1])?))),

        ("ai", "train_engine") => { let cfg = ai::TransformerConfig { emb_dim: if args.len() > 6 { num_arg(&args, 6) as usize } else { 32 }, heads: if args.len() > 7 { num_arg(&args, 7) as usize } else { 4 }, layers: if args.len() > 8 { num_arg(&args, 8) as usize } else { 2 }, context: if args.len() > 9 { num_arg(&args, 9) as usize } else { 64 } }; let lr = if args.len() > 4 { num_arg(&args, 4) } else { 0.01 }; let wd = if args.len() > 5 { num_arg(&args, 5) } else { 0.01 }; let (id, params, loss) = ai::train_engine_api(&str_arg(&args, 0), num_arg(&args, 1) as usize, if args.len() > 2 { num_arg(&args, 2) as usize } else { 4 }, if args.len() > 3 { num_arg(&args, 3) as usize } else { 2 }, lr, wd, cfg); Ok(Value::Array(Rc::new(RefCell::new(vec![Value::Num(id as f64), Value::Num(params as f64), Value::Num(loss)])))) }
        ("ai", "loss_history") => Ok(Value::Array(Rc::new(RefCell::new(ai::loss_history(num_arg(&args, 0) as usize)?.into_iter().map(Value::Num).collect())))),
        ("ai", "training_metrics") => Ok(Value::Array(Rc::new(RefCell::new(ai::training_metrics(num_arg(&args, 0) as usize)?.into_iter().map(Value::Num).collect())))),

        ("ai", "save_quantized") => Ok(Value::Num(ai::save_quantized(num_arg(&args, 0) as usize, &str_arg(&args, 1))? as f64)),
        ("ai", "load_quantized") => Ok(Value::Num(ai::load_quantized(&str_arg(&args, 0))? as f64)),
        ("ai", "export_weights") => Ok(Value::Num(ai::export_weights(num_arg(&args, 0) as usize, &str_arg(&args, 1))? as f64)),
        ("ai", "load_pretrained") => Ok(Value::Num(ai::load_pretrained(&str_arg(&args, 0))? as f64)),
        ("ai", "generate_topk") => Ok(Value::Str(ai::generate_topk(num_arg(&args, 0) as usize, &str_arg(&args, 1), num_arg(&args, 2) as usize, if args.len() > 3 { num_arg(&args, 3) } else { 0.8 }, if args.len() > 4 { num_arg(&args, 4) as usize } else { 10 })?)),
        ("ai", "device_info") => Ok(Value::Str(ai::device_info())),

        ("ai", "train_tokenizer") => { let (id, size) = ai::train_tokenizer(&str_arg(&args, 0), if args.len() > 1 { num_arg(&args, 1) as usize } else { 500 }); Ok(Value::Array(Rc::new(RefCell::new(vec![Value::Num(id as f64), Value::Num(size as f64)])))) }
        ("ai", "tokenizer_encode") => Ok(Value::Array(Rc::new(RefCell::new(ai::tokenizer_encode(num_arg(&args, 0) as usize, &str_arg(&args, 1))?.into_iter().map(|n| Value::Num(n as f64)).collect())))),
        ("ai", "tokenizer_decode") => Ok(Value::Str(ai::tokenizer_decode(num_arg(&args, 0) as usize, &num_list(&args[1]).into_iter().map(|n| n as usize).collect::<Vec<_>>())?)),
        ("ai", "tokenizer_tokens") => Ok(Value::Array(Rc::new(RefCell::new(ai::tokenizer_tokens(num_arg(&args, 0) as usize)?.into_iter().map(Value::Str).collect())))),
        ("ai", "save_tokenizer") => Ok(Value::Num(ai::save_tokenizer(num_arg(&args, 0) as usize, &str_arg(&args, 1))? as f64)),
        ("ai", "load_tokenizer") => Ok(Value::Num(ai::load_tokenizer(&str_arg(&args, 0))? as f64)),
        ("ai", "train_engine_bpe") => { let cfg = ai::TransformerConfig { emb_dim: if args.len() > 8 { num_arg(&args, 8) as usize } else { 32 }, heads: if args.len() > 9 { num_arg(&args, 9) as usize } else { 4 }, layers: if args.len() > 10 { num_arg(&args, 10) as usize } else { 2 }, context: if args.len() > 11 { num_arg(&args, 11) as usize } else { 64 } }; let (id, params, loss) = ai::train_engine_bpe(&str_arg(&args, 0), num_arg(&args, 1) as usize, num_arg(&args, 2) as usize, if args.len() > 3 { num_arg(&args, 3) as usize } else { 4 }, if args.len() > 4 { num_arg(&args, 4) as usize } else { 2 }, if args.len() > 5 { num_arg(&args, 5) } else { 0.01 }, if args.len() > 6 { num_arg(&args, 6) } else { 0.01 }, cfg)?; Ok(Value::Array(Rc::new(RefCell::new(vec![Value::Num(id as f64), Value::Num(params as f64), Value::Num(loss)])))) }
        ("ai", "generate_bpe") => Ok(Value::Str(ai::generate_bpe(num_arg(&args, 0) as usize, num_arg(&args, 1) as usize, &str_arg(&args, 2), num_arg(&args, 3) as usize, if args.len() > 4 { num_arg(&args, 4) } else { 0.8 })?)),
        _ => Err(format!("module '{module}' has no function '{method}'")),
    }
}

fn call_value(func: Value, args: Vec<Value>, env: &Rc<RefCell<Env>>) -> Result<Value, String> {
    match func {
        Value::Func(params, body, closure) => {
            let local = Env::new(Some(closure));
            for (param, arg) in params.iter().zip(args) {
                local.borrow_mut().vars.insert(param.clone(), arg);
            }
            match exec_block(&body, &local)? {
                Flow::Return(v) => Ok(v),
                Flow::Yielded(values) => Ok(Value::Array(Rc::new(RefCell::new(values)))),
                _ => Ok(Value::Nil),
            }
        }
        other => Err(format!("{} is not callable", other.display())),
    }
}

fn builtin(name: &str, args: Vec<Value>) -> Result<Value, String> {
    match name {
        "print" => {
            let parts: Vec<String> = args.iter().map(|a| a.display()).collect();
            println!("{}", parts.join(" "));
            Ok(Value::Nil)
        }
        "len" => match args.first() {
            Some(Value::Str(s)) => Ok(Value::Num(s.chars().count() as f64)),
            Some(Value::Array(items)) => Ok(Value::Num(items.borrow().len() as f64)),
            _ => Err("len() needs a string or array".into()),
        },
        "range" => {
            let (start, end) = match args.len() {
                1 => (0i64, args[0].as_num()? as i64),
                2 => (args[0].as_num()? as i64, args[1].as_num()? as i64),
                _ => return Err("range() needs 1 or 2 numbers".into()),
            };
            let items: Vec<Value> = (start..end).map(|n| Value::Num(n as f64)).collect();
            Ok(Value::Array(Rc::new(RefCell::new(items))))
        }
        "str" => Ok(Value::Str(args.first().map(|a| a.display()).unwrap_or_default())),
        "num" => match args.first() {
            Some(Value::Str(s)) => s
                .trim()
                .parse::<f64>()
                .map(Value::Num)
                .map_err(|_| format!("cannot convert '{s}' to a number")),
            Some(Value::Num(n)) => Ok(Value::Num(*n)),
            _ => Err("num() needs a string or number".into()),
        },
        "input" => {
            use std::io::Write;
            if let Some(prompt) = args.first() {
                print!("{}", prompt.display());
                std::io::stdout().flush().ok();
            }
            let mut line = String::new();
            std::io::stdin()
                .read_line(&mut line)
                .map_err(|e| format!("input failed: {e}"))?;
            Ok(Value::Str(line.trim_end_matches(['\n', '\r']).to_string()))
        }
        "type" => Ok(Value::Str(match args.first() {
            Some(Value::Num(_)) => "number".into(),
            Some(Value::Str(_)) => "string".into(),
            Some(Value::Bool(_)) => "bool".into(),
            Some(Value::Array(_)) => "list".into(),
            Some(Value::Dict(_)) => "dict".into(),
            Some(Value::Func(..)) => "function".into(),
            Some(Value::Object(name, _, _)) => name.clone(),
            Some(Value::Class(_, _)) => "class".into(),
            Some(Value::Module(_)) => "module".into(),
            Some(Value::File(_, _)) => "file".into(),
            Some(Value::Builtin(_, _)) => "function".into(),
            _ => "None".into(),
        })),
        "int" => match args.first() {
            Some(Value::Num(n)) => Ok(Value::Num(n.trunc())),
            Some(Value::Str(s)) => s
                .trim()
                .parse::<f64>()
                .map(|n| Value::Num(n.trunc()))
                .map_err(|_| format!("cannot convert '{s}' to int")),
            _ => Err("int() needs a number or string".into()),
        },
        "float" => match args.first() {
            Some(Value::Num(n)) => Ok(Value::Num(*n)),
            Some(Value::Str(s)) => s
                .trim()
                .parse::<f64>()
                .map(Value::Num)
                .map_err(|_| format!("cannot convert '{s}' to float")),
            _ => Err("float() needs a number or string".into()),
        },
        "abs" => Ok(Value::Num(args.first().map(|a| a.as_num()).transpose()?.unwrap_or(0.0).abs())),
        "sum" => match args.first() {
            Some(Value::Array(items)) => {
                let mut total = 0.0;
                for item in items.borrow().iter() {
                    total += item.as_num()?;
                }
                Ok(Value::Num(total))
            }
            _ => Err("sum() needs a list".into()),
        },
        "min" | "max" => {
            let nums: Vec<f64> = match args.first() {
                Some(Value::Array(items)) => items
                    .borrow()
                    .iter()
                    .map(|i| i.as_num())
                    .collect::<Result<_, _>>()?,
                _ => args.iter().map(|a| a.as_num()).collect::<Result<_, _>>()?,
            };
            if nums.is_empty() {
                return Err(format!("{name}() needs values"));
            }
            let result = if name == "min" {
                nums.iter().cloned().fold(f64::INFINITY, f64::min)
            } else {
                nums.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            };
            Ok(Value::Num(result))
        }
        "open" => {
            let path = args.first().map(|a| a.display()).unwrap_or_default();
            let mode = args.get(1).map(|a| a.display()).unwrap_or_else(|| "r".into());
            Ok(Value::File(path, mode))
        }
        "sorted" => match args.first() {
            Some(Value::Array(items)) => {
                let mut values = items.borrow().clone();
                values.sort_by(|a, b| {
                    a.as_num()
                        .unwrap_or(0.0)
                        .partial_cmp(&b.as_num().unwrap_or(0.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.display().cmp(&b.display()))
                });
                Ok(Value::Array(Rc::new(RefCell::new(values))))
            }
            _ => Err("sorted() needs a list".into()),
        },
        "reversed" => match args.first() {
            Some(Value::Array(items)) => {
                let mut values = items.borrow().clone();
                values.reverse();
                Ok(Value::Array(Rc::new(RefCell::new(values))))
            }
            Some(Value::Str(text)) => Ok(Value::Str(text.chars().rev().collect())),
            _ => Err("reversed() needs a list or string".into()),
        },
        "enumerate" => match args.first() {
            Some(Value::Array(items)) => {
                let pairs: Vec<Value> = items
                    .borrow()
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        Value::Array(Rc::new(RefCell::new(vec![Value::Num(i as f64), v.clone()])))
                    })
                    .collect();
                Ok(Value::Array(Rc::new(RefCell::new(pairs))))
            }
            _ => Err("enumerate() needs a list".into()),
        },
        "zip" => {
            let lists: Vec<Vec<Value>> = args
                .iter()
                .map(|a| match a {
                    Value::Array(items) => Ok(items.borrow().clone()),
                    _ => Err("zip() needs lists".to_string()),
                })
                .collect::<Result<_, _>>()?;
            let len = lists.iter().map(|l| l.len()).min().unwrap_or(0);
            let rows: Vec<Value> = (0..len)
                .map(|i| {
                    Value::Array(Rc::new(RefCell::new(
                        lists.iter().map(|l| l[i].clone()).collect(),
                    )))
                })
                .collect();
            Ok(Value::Array(Rc::new(RefCell::new(rows))))
        }
        "bool" => Ok(Value::Bool(args.first().map(|a| a.truthy()).unwrap_or(false))),
        "list" => match args.first() {
            Some(Value::Array(items)) => Ok(Value::Array(Rc::new(RefCell::new(items.borrow().clone())))),
            Some(Value::Str(text)) => Ok(Value::Array(Rc::new(RefCell::new(
                text.chars().map(|c| Value::Str(c.to_string())).collect(),
            )))),
            _ => Ok(Value::Array(Rc::new(RefCell::new(Vec::new())))),
        },
        "chr" => Ok(Value::Str(
            char::from_u32(num_arg(&args, 0) as u32)
                .map(|c| c.to_string())
                .unwrap_or_default(),
        )),
        "ord" => Ok(Value::Num(
            str_arg(&args, 0).chars().next().map(|c| c as u32 as f64).unwrap_or(0.0),
        )),
        "hex" => Ok(Value::Str(format!("0x{:x}", num_arg(&args, 0) as i64))),
        "bin" => Ok(Value::Str(format!("0b{:b}", num_arg(&args, 0) as i64))),
        "oct" => Ok(Value::Str(format!("0o{:o}", num_arg(&args, 0) as i64))),
        "round" => {
            let places = num_arg(&args, 1) as i32;
            let factor = 10f64.powi(places);
            Ok(Value::Num((num_arg(&args, 0) * factor).round() / factor))
        }
        "pow" => Ok(Value::Num(num_arg(&args, 0).powf(num_arg(&args, 1)))),
        "divmod" => Ok(arr(vec![
            Value::Num((num_arg(&args, 0) / num_arg(&args, 1)).floor()),
            Value::Num(num_arg(&args, 0) % num_arg(&args, 1)),
        ])),
        "any" => Ok(Value::Bool(list_arg(&args, 0).iter().any(|v| v.truthy()))),
        "all" => Ok(Value::Bool(list_arg(&args, 0).iter().all(|v| v.truthy()))),
        "repr" => Ok(Value::Str(args.first().map(|a| a.display()).unwrap_or_default())),
        "isinstance" => Ok(Value::Bool(true)),
        "hasattr" => Ok(Value::Bool(false)),
        "id" => Ok(Value::Num(
            args.first().map(|a| a.display().len() as f64).unwrap_or(0.0),
        )),
        "hash" => {
            let mut hash: u64 = 0xcbf29ce484222325;
            for byte in str_arg(&args, 0).bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            Ok(Value::Num(hash as f64))
        }
        "dict" => Ok(Value::Dict(Rc::new(RefCell::new(Vec::new())))),
        "set" => {
            let mut seen: Vec<Value> = Vec::new();
            for item in list_arg(&args, 0) {
                if !seen.iter().any(|v| v.display() == item.display()) {
                    seen.push(item);
                }
            }
            Ok(arr(seen))
        }
        "tuple" => Ok(arr(list_arg(&args, 0))),
        other => Err(format!("undefined function '{other}'")),
    }
}

fn exec_block(stmts: &[Stmt], env: &Rc<RefCell<Env>>) -> Result<Flow, String> {
    let mut yielded = Vec::new();
    for stmt in stmts {
        match exec(stmt, env)? {
            Flow::Normal => {}
            Flow::Yield(v) => yielded.push(v),
            Flow::Yielded(values) => yielded.extend(values),
            ret => return Ok(ret),
        }
    }
    if yielded.is_empty() {
        Ok(Flow::Normal)
    } else {
        Ok(Flow::Yielded(yielded))
    }
}

fn exec(stmt: &Stmt, env: &Rc<RefCell<Env>>) -> Result<Flow, String> {
    match stmt {
        Stmt::Let(name, expr) => {
            let value = eval(expr, env)?;
            env.borrow_mut().vars.insert(name.clone(), value);
            Ok(Flow::Normal)
        }
        Stmt::Assign(name, expr) => {
            let value = eval(expr, env)?;
            if !Env::set(env, name, value.clone()) {
                env.borrow_mut().vars.insert(name.clone(), value);
            }
            Ok(Flow::Normal)
        }
        Stmt::FnDecl(name, params, body) => {
            let func = Value::Func(params.clone(), body.clone(), env.clone());
            env.borrow_mut().vars.insert(name.clone(), func);
            Ok(Flow::Normal)
        }
        Stmt::If(cond, then, els) => {
            let child = Env::new(Some(env.clone()));
            if eval(cond, env)?.truthy() {
                exec_block(then, &child)
            } else if let Some(els) = els {
                exec_block(els, &child)
            } else {
                Ok(Flow::Normal)
            }
        }
        Stmt::While(cond, body) => {
            let mut yielded = Vec::new();
            let mut guard = 0u64;
            while eval(cond, env)?.truthy() {
                guard += 1;
                if guard > 1_000_000 {
                    return Err("while loop ran too long (over 1,000,000 times)".into());
                }
                let child = Env::new(Some(env.clone()));
                match exec_block(body, &child)? {
                    Flow::Return(v) => return Ok(Flow::Return(v)),
                    Flow::Break => break,
                    Flow::Yield(v) => yielded.push(v),
                    Flow::Yielded(values) => yielded.extend(values),
                    _ => {}
                }
            }
            if yielded.is_empty() {
                Ok(Flow::Normal)
            } else {
                Ok(Flow::Yielded(yielded))
            }
        }
        Stmt::For(name, iterable, body) => {
            let items = match eval(iterable, env)? {
                Value::Array(items) => items.borrow().clone(),
                Value::Str(text) => text.chars().map(|c| Value::Str(c.to_string())).collect(),
                other => return Err(format!("for loop needs an array, got {}", other.display())),
            };
            let mut yielded = Vec::new();
            for item in items {
                let child = Env::new(Some(env.clone()));
                child.borrow_mut().vars.insert(name.clone(), item);
                match exec_block(body, &child)? {
                    Flow::Return(v) => return Ok(Flow::Return(v)),
                    Flow::Break => break,
                    Flow::Yield(v) => yielded.push(v),
                    Flow::Yielded(values) => yielded.extend(values),
                    _ => {}
                }
            }
            if yielded.is_empty() {
                Ok(Flow::Normal)
            } else {
                Ok(Flow::Yielded(yielded))
            }
        }
        Stmt::AssignIndex(name, index, value_expr) => {
            let target = Env::get(env, name)
                .ok_or_else(|| format!("undefined variable '{name}'"))?;
            let i = eval(index, env)?.as_num().unwrap_or(0.0) as i64;
            let value = eval(value_expr, env)?;
            match target {
                Value::Array(items) => {
                    let mut items = items.borrow_mut();
                    let idx = if i < 0 { items.len() as i64 + i } else { i };
                    if idx < 0 || idx as usize >= items.len() {
                        Err(format!("array index {i} out of range (len {})", items.len()))
                    } else {
                        items[idx as usize] = value;
                        Ok(Flow::Normal)
                    }
                }
                Value::Dict(pairs) => {
                    let key = match eval(index, env)? {
                        Value::Str(s) => s,
                        other => other.display(),
                    };
                    let mut pairs = pairs.borrow_mut();
                    if let Some(slot) = pairs.iter_mut().find(|(k, _)| *k == key) {
                        slot.1 = value;
                    } else {
                        pairs.push((key, value));
                    }
                    Ok(Flow::Normal)
                }
                other => Err(format!("cannot index-assign {}", other.display())),
            }
        }
        Stmt::ClassDecl(name, parent, body) => {
            let mut methods: Vec<Stmt> = Vec::new();
            if let Some(parent_name) = parent {
                if let Some(Value::Class(_, parent_methods)) = Env::get(env, parent_name) {
                    methods.extend(parent_methods);
                }
            }
            for stmt in body.iter().filter(|s| matches!(s, Stmt::FnDecl(..))) {
                if let Stmt::FnDecl(mname, _, _) = stmt {
                    methods.retain(|m| !matches!(m, Stmt::FnDecl(n, _, _) if n == mname));
                }
                methods.push(stmt.clone());
            }
            env.borrow_mut()
                .vars
                .insert(name.clone(), Value::Class(name.clone(), methods));
            Ok(Flow::Normal)
        }
        Stmt::TryExcept(body, handler) => {
            let child = Env::new(Some(env.clone()));
            match exec_block(body, &child) {
                Ok(flow) => Ok(flow),
                Err(_) => {
                    let handler_env = Env::new(Some(env.clone()));
                    exec_block(handler, &handler_env)
                }
            }
        }
        Stmt::Import(name, alias) => {
            const MODULES: &[&str] = &["math", "random", "time", "json", "os", "sys", "string", "datetime", "collections", "itertools", "re", "base64", "csv", "statistics", "requests", "pathlib", "hashlib", "ai"];
            if !MODULES.contains(&name.as_str()) {
                return Err(format!("no module named '{name}' (available: {})", MODULES.join(", ")));
            }
            env.borrow_mut().vars.insert(
                alias.clone().unwrap_or_else(|| name.clone()),
                Value::Module(name.clone()),
            );
            Ok(Flow::Normal)
        }
        Stmt::FromImport(module, names) => {
            for name in names {
                env.borrow_mut()
                    .vars
                    .insert(name.clone(), Value::Builtin(module.clone(), name.clone()));
            }
            Ok(Flow::Normal)
        }
        Stmt::AssignAttr(name, attr, value_expr) => {
            let target = Env::get(env, name)
                .ok_or_else(|| format!("undefined variable '{name}'"))?;
            let value = eval(value_expr, env)?;
            match target {
                Value::Object(_, fields, _) => {
                    fields.borrow_mut().insert(attr.clone(), value);
                    Ok(Flow::Normal)
                }
                other => Err(format!("cannot set attribute on {}", other.display())),
            }
        }
        Stmt::Break => Ok(Flow::Break),
        Stmt::Continue => Ok(Flow::Continue),
        Stmt::Pass => Ok(Flow::Normal),
        Stmt::Yield(expr) => Ok(Flow::Yield(eval(expr, env)?)),
        Stmt::Raise(expr) => Err(eval(expr, env)?.display()),
        Stmt::Assert(expr) => {
            if eval(expr, env)?.truthy() {
                Ok(Flow::Normal)
            } else {
                Err("assertion failed".into())
            }
        }
        Stmt::With(expr, name, body) => {
            let value = eval(expr, env)?;
            let child = Env::new(Some(env.clone()));
            child.borrow_mut().vars.insert(name.clone(), value);
            exec_block(body, &child)
        }
        Stmt::Decorated(decorator, inner) => {
            exec(inner, env)?;
            if let Stmt::FnDecl(fname, _, _) = inner.as_ref() {
                let func = Env::get(env, fname)
                    .ok_or_else(|| format!("undefined function '{fname}'"))?;
                let decorator_fn = Env::get(env, decorator)
                    .ok_or_else(|| format!("undefined decorator '{decorator}'"))?;
                let wrapped = call_value(decorator_fn, vec![func], env)?;
                env.borrow_mut().vars.insert(fname.clone(), wrapped);
            }
            Ok(Flow::Normal)
        }
        Stmt::Return(expr) => Ok(Flow::Return(eval(expr, env)?)),
        Stmt::ExprStmt(expr) => {
            eval(expr, env)?;
            Ok(Flow::Normal)
        }
    }
}

// Python-style syntax support: indentation blocks, def, elif, colons.
// Transforms Python-like source into Portex brace syntax before lexing.
fn expand_fstrings(src: &str) -> String {
    let mut out = String::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == 'f'
            && i + 1 < chars.len()
            && chars[i + 1] == '"'
            && (i == 0 || !(chars[i - 1].is_alphanumeric() || chars[i - 1] == '_'))
        {
            i += 2;
            let mut parts: Vec<String> = Vec::new();
            let mut text = String::new();
            while i < chars.len() && chars[i] != '"' {
                if chars[i] == '{' {
                    if !text.is_empty() {
                        parts.push(format!("\"{}\"", text.replace('"', "\\\"")));
                        text.clear();
                    }
                    i += 1;
                    let mut expr = String::new();
                    while i < chars.len() && chars[i] != '}' {
                        expr.push(chars[i]);
                        i += 1;
                    }
                    i += 1;
                    parts.push(format!("str({})", expr.trim()));
                } else {
                    text.push(chars[i]);
                    i += 1;
                }
            }
            i += 1;
            if !text.is_empty() || parts.is_empty() {
                parts.push(format!("\"{}\"", text.replace('"', "\\\"")));
            }
            out.push_str(&parts.join(" + "));
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn preprocess_python_style(src: &str) -> String {
    let src_owned = expand_fstrings(src);
    let src = &src_owned;
    // If the file already uses braces for blocks, leave it alone.
    if src.contains('{') && !src.lines().any(|l| l.trim_end().ends_with(':')) {
        return src.to_string();
    }
    let mut out: Vec<String> = Vec::new();
    let mut indents: Vec<usize> = vec![0];
    for raw_line in src.lines() {
        let line = raw_line.trim_end();
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        let indent = line.len() - trimmed.len();
        // elif / else close the previous block first
        if trimmed.starts_with("elif ") || trimmed == "else:" || trimmed.starts_with("else:") {
            if indents.len() > 1 {
                indents.pop();
                let cond = if let Some(rest) = trimmed.strip_prefix("elif ") {
                    format!("else if {}", rest.trim_end_matches(':'))
                } else {
                    "else".to_string()
                };
                out.push(format!("}} {cond} {{"));
                indents.push(indent);
                continue;
            }
        }
        while indents.len() > 1 && indent <= *indents.last().unwrap() {
            indents.pop();
            out.push("}".to_string());
        }
        if trimmed.ends_with(':') && !trimmed.starts_with("print") {
            out.push(format!("{} {{", trimmed.trim_end_matches(':')));
            indents.push(indent);
        } else {
            out.push(trimmed.to_string());
        }
    }
    while indents.len() > 1 {
        indents.pop();
        out.push("}".to_string());
    }
    out.join("\n")
}

fn load_program(path: &str) -> Vec<Stmt> {
    let src = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot read {path}: {e}");
            exit(1);
        }
    };
    let src = preprocess_python_style(&src);
    let result = lex(&src).and_then(|toks| {
        let mut parser = Parser { toks, pos: 0 };
        parser.program()
    });
    match result {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Portex syntax error: {e}");
            exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let usage = || {
        eprintln!("Portex programming language v0.15.0");
        eprintln!("usage:");
        eprintln!("  portex run <file.px>            run with the interpreter");
        eprintln!("  portex build <file.px> [-o out] compile to a native executable");
        eprintln!("  portex emit-rust <file.px>      show the generated Rust code");
        eprintln!("  portex <file.px>                same as run");
        eprintln!("  portex --version                show version");
        eprintln!("  portex --help                   show this help");
        eprintln!("  portex check <file.px>          parse and report syntax errors");
        eprintln!("  portex lint <file.px>           check + style warnings");
        eprintln!("  portex fmt <file.px>            format in place (whitespace)");
        eprintln!("  portex repl                     interactive prompt");
        eprintln!("  portex new <name>               create a new project");
        eprintln!("  portex test                     run tests/*.px");
    };
    if args.len() < 2 {
        usage();
        exit(2);
    }
    match args[1].as_str() {
        "--version" | "-V" | "version" => println!("portex 0.15.0"),
        "--help" | "-h" | "help" => usage(),
        "check" => {
            let Some(path) = args.get(2) else { usage(); exit(2) };
            let program = load_program(path);
            println!("{path}: ok ({} statements)", program.len());
        }
        "lint" => {
            let Some(path) = args.get(2) else { usage(); exit(2) };
            let src = fs::read_to_string(path).unwrap_or_else(|e| { eprintln!("cannot read {path}: {e}"); exit(1) });
            let _ = load_program(path);
            let mut warnings = 0;
            for (i, line) in src.lines().enumerate() {
                if line.contains('\t') { println!("{path}:{}: warning: tab character, use spaces", i + 1); warnings += 1; }
                if line.len() > 120 { println!("{path}:{}: warning: line longer than 120 characters", i + 1); warnings += 1; }
                if line.ends_with(' ') { println!("{path}:{}: warning: trailing whitespace", i + 1); warnings += 1; }
            }
            println!("{path}: lint done, {warnings} warning(s)");
        }
        "fmt" => {
            let Some(path) = args.get(2) else { usage(); exit(2) };
            let src = fs::read_to_string(path).unwrap_or_else(|e| { eprintln!("cannot read {path}: {e}"); exit(1) });
            let _ = load_program(path);
            let mut out: Vec<String> = src.lines().map(|l| l.trim_end().replace('\t', "    ")).collect();
            while out.last().map(|l| l.is_empty()).unwrap_or(false) { out.pop(); }
            fs::write(path, out.join("\n") + "\n").unwrap_or_else(|e| { eprintln!("cannot write {path}: {e}"); exit(1) });
            println!("formatted {path}");
        }
        "repl" => {
            use std::io::{BufRead, Write};
            println!("Portex 0.15.0 REPL - type code, Ctrl+C to exit");
            let global = Env::new(None);
            let stdin = std::io::stdin();
            loop {
                print!("portex> ");
                let _ = std::io::stdout().flush();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 { break; }
                let line = line.trim();
                if line.is_empty() { continue; }
                if line == "exit" || line == "quit" { break; }
                let src = preprocess_python_style(line);
                match lex(&src).and_then(|toks| { let mut p = Parser { toks, pos: 0 }; p.program() }) {
                    Ok(program) => {
                        if let Err(e) = exec_block(&program, &global) {
                            eprintln!("Portex error: {e}");
                        }
                    }
                    Err(e) => eprintln!("Portex error: {e}"),
                }
            }
        }
        "new" => {
            let Some(name) = args.get(2) else { usage(); exit(2) };
            let dir = std::path::Path::new(name);
            if dir.exists() { eprintln!("{name} already exists"); exit(1); }
            fs::create_dir_all(dir).unwrap_or_else(|e| { eprintln!("cannot create {name}: {e}"); exit(1) });
            fs::write(dir.join("portex.toml"), format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[dependencies]\n")).unwrap();
            fs::write(dir.join("main.px"), "print(\"Hello from Portex!\")\n").unwrap();
            fs::write(dir.join("README.md"), format!("# {name}\n\nA Portex project. Run it with:\n\n    portex run main.px\n")).unwrap();
            println!("created project {name}/ (portex.toml, main.px, README.md)");
        }
        "test" => {
            let mut passed = 0;
            let mut failed = 0;
            if let Ok(entries) = fs::read_dir("tests") {
                let mut files: Vec<_> = entries.flatten().map(|e| e.path())
                    .filter(|p| p.extension().map(|e| e == "px").unwrap_or(false)).collect();
                files.sort();
                for file in files {
                    let path = file.to_string_lossy().to_string();
                    let program = load_program(&path);
                    let global = Env::new(None);
                    match exec_block(&program, &global) {
                        Ok(_) => { println!("PASS {path}"); passed += 1; }
                        Err(e) => { println!("FAIL {path}: {e}"); failed += 1; }
                    }
                }
            }
            println!("{passed} passed, {failed} failed");
            if failed > 0 { exit(1); }
        }
        "run" => {
            let Some(path) = args.get(2) else { usage(); exit(2) };
            let program = load_program(path);
            let global = Env::new(None);
            if let Err(e) = exec_block(&program, &global) {
                eprintln!("Portex error: {e}");
                exit(1);
            }
        }
        "build" => {
            let Some(path) = args.get(2) else { usage(); exit(2) };
            let program = load_program(path);
            let output = if args.get(3).map(|s| s.as_str()) == Some("-o") {
                args.get(4).cloned().unwrap_or_else(|| "portex-out".into())
            } else {
                std::path::Path::new(path)
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "portex-out".into())
            };
            match codegen::build_native(&program, std::path::Path::new(&output)) {
                Ok(()) => println!("compiled {path} -> ./{output} (native executable)"),
                Err(e) => {
                    eprintln!("Portex compile error: {e}");
                    exit(1);
                }
            }
        }
        "emit-rust" => {
            let Some(path) = args.get(2) else { usage(); exit(2) };
            let program = load_program(path);
            println!("{}", codegen::compile_to_rust(&program));
        }
        path => {
            let program = load_program(path);
            let global = Env::new(None);
            if let Err(e) = exec_block(&program, &global) {
                eprintln!("Portex error: {e}");
                exit(1);
            }
        }
    }
}
