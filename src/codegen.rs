// Portex compiler backend: Portex AST -> Rust source -> native executable (via rustc).
// This makes Portex a compiled language, not only an interpreter.

use crate::{Expr, Stmt};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const RUNTIME: &str = r#"
#[derive(Clone)]
enum Value { Num(f64), Str(String), Bool(bool), Nil, Array(Vec<Value>), Dict(Vec<(String, Value)>), Object(String, std::collections::HashMap<String, Value>), Module(String), File(String, String) }
impl Value {
    fn display(&self) -> String {
        match self {
            Value::Num(n) => if n.fract() == 0.0 && n.abs() < 1e15 { format!("{}", *n as i64) } else { format!("{n}") },
            Value::Str(s) => s.clone(),
            Value::Bool(b) => b.to_string(),
            Value::Nil => "nil".into(),
            Value::Array(items) => {
                let parts: Vec<String> = items.iter().map(|v| v.display()).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Object(name, fields) => {
                let parts: Vec<String> = fields.iter().map(|(k, v)| format!("{k}={}", v.display())).collect();
                format!("{name}({})", parts.join(", "))
            }
            Value::Module(name) => format!("<module {name}>"),
            Value::File(path, _) => format!("<file {path}>"),
            Value::Dict(pairs) => {
                let parts: Vec<String> = pairs.iter().map(|(k, v)| format!("'{k}': {}", match v {
                    Value::Str(s) => format!("'{s}'"),
                    other => other.display(),
                })).collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }
    fn truthy(&self) -> bool {
        match self { Value::Bool(b) => *b, Value::Nil => false, Value::Num(n) => *n != 0.0, _ => true }
    }
    fn num(&self) -> f64 {
        match self { Value::Num(n) => *n, other => panic!("expected a number, got {}", other.display()) }
    }
}
fn vx_bin(op: &str, l: Value, r: Value) -> Value {
    match op {
        "+" => match (&l, &r) {
            (Value::Str(a), _) => Value::Str(format!("{}{}", a, r.display())),
            (_, Value::Str(b)) => Value::Str(format!("{}{}", l.display(), b)),
            _ => Value::Num(l.num() + r.num()),
        },
        "-" => Value::Num(l.num() - r.num()),
        "*" => Value::Num(l.num() * r.num()),
        "/" => { let d = r.num(); if d == 0.0 { panic!("division by zero"); } Value::Num(l.num() / d) }
        "%" => Value::Num(l.num() % r.num()),
        "==" => Value::Bool(l.display() == r.display()),
        "!=" => Value::Bool(l.display() != r.display()),
        "<" => Value::Bool(l.num() < r.num()),
        "<=" => Value::Bool(l.num() <= r.num()),
        ">" => Value::Bool(l.num() > r.num()),
        ">=" => Value::Bool(l.num() >= r.num()),
        _ => panic!("unknown operator {op}"),
    }
}
fn vx_print(args: Vec<Value>) -> Value {
    let parts: Vec<String> = args.iter().map(|a| a.display()).collect();
    println!("{}", parts.join(" "));
    Value::Nil
}
fn vx_len(v: Value) -> Value {
    match v {
        Value::Str(s) => Value::Num(s.chars().count() as f64),
        Value::Array(items) => Value::Num(items.len() as f64),
        _ => panic!("len() needs a string or array"),
    }
}
fn vx_index(t: Value, i: Value) -> Value {
    let idx = match &i { Value::Num(n) => *n as i64, _ => 0 };
    match t {
        Value::Array(items) => {
            let real = if idx < 0 { items.len() as i64 + idx } else { idx };
            if real < 0 || real as usize >= items.len() { panic!("array index {idx} out of range"); }
            items[real as usize].clone()
        }
        Value::Dict(pairs) => {
            let key = i.display();
            pairs.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("key '{key}' not found"))
        }
        Value::Str(text) => {
            let chars: Vec<char> = text.chars().collect();
            let real = if idx < 0 { chars.len() as i64 + idx } else { idx };
            if real < 0 || real as usize >= chars.len() { panic!("string index {idx} out of range"); }
            Value::Str(chars[real as usize].to_string())
        }
        other => panic!("cannot index {}", other.display()),
    }
}
fn vx_set_index(t: Value, i: Value, v: Value) -> Value {
    let idx = match &i { Value::Num(n) => *n as i64, _ => 0 };
    match t {
        Value::Array(mut items) => {
            let real = if idx < 0 { items.len() as i64 + idx } else { idx };
            if real < 0 || real as usize >= items.len() { panic!("array index {idx} out of range"); }
            items[real as usize] = v;
            Value::Array(items)
        }
        Value::Dict(mut pairs) => {
            let key = i.display();
            if let Some(slot) = pairs.iter_mut().find(|(k, _)| *k == key) {
                slot.1 = v;
            } else {
                pairs.push((key, v));
            }
            Value::Dict(pairs)
        }
        other => panic!("cannot index-assign {}", other.display()),
    }
}
fn vx_push(t: Value, v: Value) -> Value {
    match t {
        Value::Array(mut items) => { items.push(v); Value::Array(items) }
        other => panic!("push() needs an array, got {}", other.display()),
    }
}
fn vx_range(args: Vec<Value>) -> Value {
    let (start, end) = match args.len() {
        1 => (0i64, args[0].num() as i64),
        2 => (args[0].num() as i64, args[1].num() as i64),
        _ => panic!("range() needs 1 or 2 numbers"),
    };
    Value::Array((start..end).map(|n| Value::Num(n as f64)).collect())
}
fn vx_method(t: Value, method: &str, args: Vec<Value>) -> Value {
    match (&t, method) {
        (Value::Array(items), "append") => {
            let mut items = items.clone();
            items.push(args.into_iter().next().expect("append() needs a value"));
            Value::Array(items)
        }
        (Value::Array(items), "pop") => items.last().cloned().unwrap_or(Value::Nil),
        (Value::Str(text), "upper") => Value::Str(text.to_uppercase()),
        (Value::Str(text), "lower") => Value::Str(text.to_lowercase()),
        (Value::Str(text), "strip") => Value::Str(text.trim().to_string()),
        (Value::Str(text), "split") => {
            let sep = args.first().map(|a| a.display()).unwrap_or_else(|| " ".into());
            Value::Array(text.split(&sep).map(|s| Value::Str(s.to_string())).collect())
        }
        (Value::Str(text), "replace") => Value::Str(text.replace(&args[0].display(), &args[1].display())),
        (Value::Dict(pairs), "keys") => Value::Array(pairs.iter().map(|(k, _)| Value::Str(k.clone())).collect()),
        (Value::Dict(pairs), "values") => Value::Array(pairs.iter().map(|(_, v)| v.clone()).collect()),
        (Value::Dict(pairs), "get") => {
            let key = args.first().map(|a| a.display()).unwrap_or_default();
            pairs.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone()).unwrap_or(Value::Nil)
        }
        (Value::Str(sep), "join") => match args.first() {
            Some(Value::Array(items)) => Value::Str(
                items.iter().map(|v| v.display()).collect::<Vec<_>>().join(sep)),
            _ => panic!("join() needs a list"),
        },
        (Value::Str(template), "format") => {
            let mut result = template.clone();
            for arg in &args {
                result = result.replacen("{}", &arg.display(), 1);
            }
            Value::Str(result)
        }
        (Value::File(path, _), "read") => Value::Str(
            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))),
        (Value::File(path, _), "write") => {
            std::fs::write(path, args.first().map(|a| a.display()).unwrap_or_default())
                .unwrap_or_else(|e| panic!("cannot write {path}: {e}"));
            Value::Nil
        }
        (Value::File(_, _), "close") => Value::Nil,
        _ => vx_method_extra(&t, method, args),
    }
}
fn vx_input(prompt: Value) -> Value {
    use std::io::Write;
    print!("{}", prompt.display());
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).expect("input failed");
    Value::Str(line.trim_end_matches(['\n', '\r']).to_string())
}
fn vx_type(v: Value) -> Value {
    Value::Str(match v {
        Value::Num(_) => "number".into(),
        Value::Str(_) => "string".into(),
        Value::Bool(_) => "bool".into(),
        Value::Array(_) => "list".into(),
        Value::Dict(_) => "dict".into(),
        Value::Nil => "None".into(),
        Value::Object(name, _) => name,
        Value::Module(_) => "module".into(),
        Value::File(_, _) => "file".into(),
    })
}
fn vx_int(v: Value) -> Value {
    match v {
        Value::Num(n) => Value::Num(n.trunc()),
        Value::Str(s) => Value::Num(s.trim().parse::<f64>().unwrap_or_else(|_| panic!("cannot convert '{s}' to int")).trunc()),
        _ => panic!("int() needs a number or string"),
    }
}
fn vx_float(v: Value) -> Value {
    match v {
        Value::Num(n) => Value::Num(n),
        Value::Str(s) => Value::Num(s.trim().parse().unwrap_or_else(|_| panic!("cannot convert '{s}' to float"))),
        _ => panic!("float() needs a number or string"),
    }
}
fn vx_sum(v: Value) -> Value {
    match v {
        Value::Array(items) => Value::Num(items.iter().map(|i| i.num()).sum()),
        _ => panic!("sum() needs a list"),
    }
}
fn vx_minmax(name: &str, args: Vec<Value>) -> Value {
    let nums: Vec<f64> = match args.first() {
        Some(Value::Array(items)) => items.iter().map(|i| i.num()).collect(),
        _ => args.iter().map(|a| a.num()).collect(),
    };
    if name == "min" {
        Value::Num(nums.iter().cloned().fold(f64::INFINITY, f64::min))
    } else {
        Value::Num(nums.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
    }
}
fn vx_get_attr(t: Value, attr: &str) -> Value {
    match t {
        Value::Object(_, fields) => fields.get(attr).cloned()
            .unwrap_or_else(|| panic!("object has no attribute '{attr}'")),
        Value::Module(ref name) => match (name.as_str(), attr) {
            ("math", "pi") => Value::Num(std::f64::consts::PI),
            ("math", "e") => Value::Num(std::f64::consts::E),
            ("math", "tau") => Value::Num(std::f64::consts::TAU),
            ("math", "inf") => Value::Num(f64::INFINITY),
            ("string", "ascii_letters") => Value::Str("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ".into()),
            ("string", "ascii_lowercase") => Value::Str("abcdefghijklmnopqrstuvwxyz".into()),
            ("string", "ascii_uppercase") => Value::Str("ABCDEFGHIJKLMNOPQRSTUVWXYZ".into()),
            ("string", "digits") => Value::Str("0123456789".into()),
            ("sys", "platform") => Value::Str(std::env::consts::OS.into()),
            ("sys", "version") => Value::Str("Portex 0.15.0".into()),
            ("sys", "argv") => Value::Array(std::env::args().map(Value::Str).collect()),
            ("os", "path") => Value::Module("os.path".into()),
            ("os", "name") => Value::Str(std::env::consts::OS.into()),
            _ => panic!("module '{name}' has no attribute '{attr}'"),
        },
        other => panic!("{} has no attribute '{attr}'", other.display()),
    }
}
fn vx_set_attr(t: Value, attr: &str, v: Value) -> Value {
    match t {
        Value::Object(name, mut fields) => {
            fields.insert(attr.to_string(), v);
            Value::Object(name, fields)
        }
        other => panic!("cannot set attribute on {}", other.display()),
    }
}
fn vx_to_matrix(v: &Value) -> ai::Matrix {
    match v {
        Value::Array(rows) => rows.iter().map(|row| match row {
            Value::Array(cells) => cells.iter().map(|c| c.num()).collect(),
            Value::Num(n) => vec![*n],
            other => panic!("tensor rows must be lists of numbers, got {}", other.display()),
        }).collect(),
        other => panic!("expected a tensor (list of lists), got {}", other.display()),
    }
}
fn vx_from_matrix(m: ai::Matrix) -> Value {
    Value::Array(m.into_iter().map(|row| Value::Array(row.into_iter().map(Value::Num).collect())).collect())
}
fn vx_num_list(v: &Value) -> Vec<f64> {
    match v { Value::Array(items) => items.iter().map(|i| i.num()).collect(), _ => Vec::new() }
}
fn vx_to_nd(v: &Value) -> ai::TensorND {
    fn shape_of(v: &Value) -> Vec<usize> {
        match v {
            Value::Array(items) => {
                let mut shape = vec![items.len()];
                if let Some(first) = items.first() { shape.extend(shape_of(first)); }
                shape
            }
            _ => Vec::new(),
        }
    }
    fn flatten(v: &Value, out: &mut Vec<f64>) {
        match v {
            Value::Array(items) => { for item in items { flatten(item, out); } }
            other => out.push(other.num()),
        }
    }
    let mut data = Vec::new();
    flatten(v, &mut data);
    ai::TensorND::new(shape_of(v), data).unwrap()
}
fn vx_from_nd(t: &ai::TensorND) -> Value {
    fn build(shape: &[usize], data: &[f64]) -> Value {
        if shape.len() <= 1 {
            return Value::Array(data.iter().map(|v| Value::Num(*v)).collect());
        }
        let chunk: usize = shape[1..].iter().product();
        Value::Array((0..shape[0]).map(|i| build(&shape[1..], &data[i * chunk..(i + 1) * chunk])).collect())
    }
    build(&t.shape, &t.data)
}
fn vx_module(module: &str, method: &str, args: Vec<Value>) -> Value {
    match (module, method) {
        ("math", "sqrt") => Value::Num(args.first().map(|a| a.num()).unwrap_or(0.0).sqrt()),
        ("math", "floor") => Value::Num(args.first().map(|a| a.num()).unwrap_or(0.0).floor()),
        ("math", "ceil") => Value::Num(args.first().map(|a| a.num()).unwrap_or(0.0).ceil()),
        ("math", "pow") => Value::Num(args.first().map(|a| a.num()).unwrap_or(0.0)
            .powf(args.get(1).map(|a| a.num()).unwrap_or(0.0))),
        ("random", "randint") => {
            let lo = args.first().map(|a| a.num()).unwrap_or(0.0) as i64;
            let hi = args.get(1).map(|a| a.num()).unwrap_or(100.0) as i64;
            let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64).unwrap_or(42);
            Value::Num((lo + (seed % ((hi - lo + 1).max(1) as u64)) as i64) as f64)
        }
        ("random", "choice") => match args.first() {
            Some(Value::Array(items)) => {
                let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as usize).unwrap_or(0);
                items[seed % items.len()].clone()
            }
            _ => panic!("choice() needs a list"),
        },
        ("time", "sleep") => {
            std::thread::sleep(std::time::Duration::from_secs_f64(
                args.first().map(|a| a.num()).unwrap_or(0.0).max(0.0)));
            Value::Nil
        }
        ("time", "time") => Value::Num(std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)),
        ("json", "dumps") => Value::Str(args.first().map(vx_to_json).unwrap_or_default()),
        ("os", "getcwd") => Value::Str(std::env::current_dir()
            .map(|p| p.display().to_string()).unwrap_or_default()),
        ("os", "listdir") => {
            let path = args.first().map(|a| a.display()).unwrap_or_else(|| ".".into());
            Value::Array(std::fs::read_dir(&path)
                .unwrap_or_else(|e| panic!("cannot list {path}: {e}"))
                .filter_map(|e| e.ok())
                .map(|e| Value::Str(e.file_name().to_string_lossy().to_string()))
                .collect())
        }
        _ => vx_module_extra(module, method, args),
    }
}
fn vx_open(path: Value, mode: Value) -> Value {
    Value::File(path.display(), mode.display())
}
fn vx_sorted(v: Value) -> Value {
    match v {
        Value::Array(mut items) => {
            items.sort_by(|a, b| a.num().partial_cmp(&b.num()).unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.display().cmp(&b.display())));
            Value::Array(items)
        }
        _ => panic!("sorted() needs a list"),
    }
}
fn vx_reversed(v: Value) -> Value {
    match v {
        Value::Array(mut items) => { items.reverse(); Value::Array(items) }
        Value::Str(text) => Value::Str(text.chars().rev().collect()),
        _ => panic!("reversed() needs a list or string"),
    }
}
fn vx_enumerate(v: Value) -> Value {
    match v {
        Value::Array(items) => Value::Array(items.into_iter().enumerate()
            .map(|(i, item)| Value::Array(vec![Value::Num(i as f64), item])).collect()),
        _ => panic!("enumerate() needs a list"),
    }
}
fn vx_zip(args: Vec<Value>) -> Value {
    let lists: Vec<Vec<Value>> = args.into_iter().map(|a| match a {
        Value::Array(items) => items,
        _ => panic!("zip() needs lists"),
    }).collect();
    let len = lists.iter().map(|l| l.len()).min().unwrap_or(0);
    Value::Array((0..len).map(|i| Value::Array(
        lists.iter().map(|l| l[i].clone()).collect())).collect())
}
fn vx_slice(t: Value, start: Value, end: Value) -> Value {
    let start_i = match start { Value::Num(n) => n as i64, _ => 0 };
    match t {
        Value::Array(items) => {
            let len = items.len() as i64;
            let from = if start_i < 0 { (len + start_i).max(0) } else { start_i.min(len) };
            let to = match end {
                Value::Num(n) => { let e = n as i64; if e < 0 { (len + e).max(0) } else { e.min(len) } }
                _ => len,
            };
            if from < to { Value::Array(items[from as usize..to as usize].to_vec()) }
            else { Value::Array(Vec::new()) }
        }
        Value::Str(text) => {
            let chars: Vec<char> = text.chars().collect();
            let len = chars.len() as i64;
            let from = if start_i < 0 { (len + start_i).max(0) } else { start_i.min(len) };
            let to = match end {
                Value::Num(n) => { let e = n as i64; if e < 0 { (len + e).max(0) } else { e.min(len) } }
                _ => len,
            };
            if from < to { Value::Str(chars[from as usize..to as usize].iter().collect()) }
            else { Value::Str(String::new()) }
        }
        other => panic!("cannot slice {}", other.display()),
    }
}
fn vx_contains(l: Value, r: Value) -> bool {
    match &r {
        Value::Array(items) => items.iter().any(|item| item.display() == l.display()),
        Value::Str(text) => text.contains(&l.display()),
        Value::Dict(pairs) => pairs.iter().any(|(k, _)| *k == l.display()),
        _ => false,
    }
}
fn vx_items(v: Value) -> Vec<Value> {
    match v {
        Value::Array(items) => items,
        Value::Str(text) => text.chars().map(|c| Value::Str(c.to_string())).collect(),
        Value::Dict(pairs) => pairs.into_iter().map(|(k, _)| Value::Str(k)).collect(),
        Value::Object(_, _) | Value::Module(_) | Value::File(_, _) => panic!("for loop needs a list"),
        other => panic!("for loop needs an array, got {}", other.display()),
    }
}
fn vx_str(v: Value) -> Value { Value::Str(v.display()) }
fn vx_num(v: Value) -> Value {
    match v {
        Value::Num(n) => Value::Num(n),
        Value::Str(s) => Value::Num(s.trim().parse().unwrap_or_else(|_| panic!("cannot convert '{s}' to a number"))),
        _ => panic!("num() needs a string or number"),
    }
}
fn vx_num_arg(args: &[Value], i: usize) -> f64 {
    args.get(i).map(|a| a.num()).unwrap_or(0.0)
}
fn vx_list_arg(args: &[Value], i: usize) -> Vec<Value> {
    match args.get(i) {
        Some(Value::Array(items)) => items.clone(),
        Some(Value::Str(text)) => text.chars().map(|c| Value::Str(c.to_string())).collect(),
        _ => Vec::new(),
    }
}
fn vx_str_arg(args: &[Value], i: usize) -> String {
    args.get(i).map(|a| a.display()).unwrap_or_default()
}
fn vx_to_json(value: &Value) -> String {
    match value {
        Value::Nil => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Num(_) => value.display(),
        Value::Str(text) => format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\"")),
        Value::Array(items) => format!("[{}]", items.iter().map(vx_to_json).collect::<Vec<_>>().join(", ")),
        Value::Dict(pairs) => format!("{{{}}}", pairs.iter().map(|(k, v)| format!("\"{k}\": {}", vx_to_json(v))).collect::<Vec<_>>().join(", ")),
        other => format!("\"{}\"", other.display()),
    }
}
fn vx_parse_json(text: &str) -> Value {
    let chars: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    fn skip(chars: &[char], pos: &mut usize) {
        while *pos < chars.len() && chars[*pos].is_whitespace() { *pos += 1; }
    }
    fn parse(chars: &[char], pos: &mut usize) -> Value {
        skip(chars, pos);
        match chars.get(*pos) {
            Some('{') => {
                *pos += 1;
                let mut pairs = Vec::new();
                loop {
                    skip(chars, pos);
                    if chars.get(*pos) == Some(&'}') { *pos += 1; break; }
                    let key = match parse(chars, pos) { Value::Str(s) => s, _ => panic!("json key must be a string") };
                    skip(chars, pos);
                    *pos += 1;
                    let value = parse(chars, pos);
                    pairs.push((key, value));
                    skip(chars, pos);
                    if chars.get(*pos) == Some(&',') { *pos += 1; }
                }
                Value::Dict(pairs)
            }
            Some('[') => {
                *pos += 1;
                let mut items = Vec::new();
                loop {
                    skip(chars, pos);
                    if chars.get(*pos) == Some(&']') { *pos += 1; break; }
                    items.push(parse(chars, pos));
                    skip(chars, pos);
                    if chars.get(*pos) == Some(&',') { *pos += 1; }
                }
                Value::Array(items)
            }
            Some('"') => {
                *pos += 1;
                let mut out = String::new();
                while *pos < chars.len() && chars[*pos] != '"' {
                    if chars[*pos] == '\\' && *pos + 1 < chars.len() {
                        *pos += 1;
                        out.push(match chars[*pos] { 'n' => '\n', 't' => '\t', other => other });
                    } else {
                        out.push(chars[*pos]);
                    }
                    *pos += 1;
                }
                *pos += 1;
                Value::Str(out)
            }
            Some(_) => {
                let start = *pos;
                while *pos < chars.len() && !matches!(chars[*pos], ',' | ']' | '}' | ' ' | '\n' | '\t') { *pos += 1; }
                let word: String = chars[start..*pos].iter().collect();
                match word.as_str() {
                    "true" => Value::Bool(true),
                    "false" => Value::Bool(false),
                    "null" => Value::Nil,
                    _ => Value::Num(word.parse().unwrap_or_else(|_| panic!("invalid json value"))),
                }
            }
            None => panic!("empty json"),
        }
    }
    parse(&chars, &mut pos)
}
const VX_B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
fn vx_b64_encode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        out.push(VX_B64[(b[0] >> 2) as usize] as char);
        out.push(VX_B64[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 { VX_B64[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { VX_B64[(b[2] & 63) as usize] as char } else { '=' });
    }
    out
}
fn vx_b64_decode(text: &str) -> String {
    let mut vals = Vec::new();
    for c in text.bytes() {
        if c == b'=' { break; }
        if let Some(v) = VX_B64.iter().position(|&x| x == c) { vals.push(v as u8); }
    }
    let mut bytes = Vec::new();
    for chunk in vals.chunks(4) {
        if chunk.len() >= 2 { bytes.push((chunk[0] << 2) | (chunk[1] >> 4)); }
        if chunk.len() >= 3 { bytes.push(((chunk[1] & 15) << 4) | (chunk[2] >> 2)); }
        if chunk.len() >= 4 { bytes.push(((chunk[2] & 3) << 6) | chunk[3]); }
    }
    String::from_utf8_lossy(&bytes).to_string()
}
fn vx_now_string() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let days = secs / 86400;
    let (mut y, mut rem) = (1970i64, days as i64);
    loop {
        let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
        let year_days = if leap { 366 } else { 365 };
        if rem < year_days { break; }
        rem -= year_days;
        y += 1;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let months = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut m = 0usize;
    while rem >= months[m] { rem -= months[m]; m += 1; }
    let day_secs = secs % 86400;
    format!("{y:04}-{:02}-{:02} {:02}:{:02}:{:02}", m + 1, rem + 1, day_secs / 3600, (day_secs % 3600) / 60, day_secs % 60)
}
fn vx_builtin(name: &str, args: Vec<Value>) -> Value {
    match name {
        "chr" => Value::Str(char::from_u32(vx_num_arg(&args, 0) as u32).map(|c| c.to_string()).unwrap_or_default()),
        "ord" => Value::Num(vx_str_arg(&args, 0).chars().next().map(|c| c as u32 as f64).unwrap_or(0.0)),
        "hex" => Value::Str(format!("0x{:x}", vx_num_arg(&args, 0) as i64)),
        "bin" => Value::Str(format!("0b{:b}", vx_num_arg(&args, 0) as i64)),
        "oct" => Value::Str(format!("0o{:o}", vx_num_arg(&args, 0) as i64)),
        "round" => {
            let factor = 10f64.powi(vx_num_arg(&args, 1) as i32);
            Value::Num((vx_num_arg(&args, 0) * factor).round() / factor)
        }
        "pow" => Value::Num(vx_num_arg(&args, 0).powf(vx_num_arg(&args, 1))),
        "divmod" => Value::Array(vec![
            Value::Num((vx_num_arg(&args, 0) / vx_num_arg(&args, 1)).floor()),
            Value::Num(vx_num_arg(&args, 0) % vx_num_arg(&args, 1)),
        ]),
        "any" => Value::Bool(vx_list_arg(&args, 0).iter().any(|v| v.truthy())),
        "all" => Value::Bool(vx_list_arg(&args, 0).iter().all(|v| v.truthy())),
        "repr" => Value::Str(args.first().map(|a| a.display()).unwrap_or_default()),
        "isinstance" => Value::Bool(true),
        "hasattr" => Value::Bool(false),
        "id" => Value::Num(args.first().map(|a| a.display().len() as f64).unwrap_or(0.0)),
        "hash" => {
            let mut hash: u64 = 0xcbf29ce484222325;
            for byte in vx_str_arg(&args, 0).bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            Value::Num(hash as f64)
        }
        "dict" => Value::Dict(Vec::new()),
        "set" => {
            let mut seen: Vec<Value> = Vec::new();
            for item in vx_list_arg(&args, 0) {
                if !seen.iter().any(|v| v.display() == item.display()) { seen.push(item); }
            }
            Value::Array(seen)
        }
        "tuple" => Value::Array(vx_list_arg(&args, 0)),
        other => panic!("undefined function '{other}'"),
    }
}
fn vx_method_extra(t: &Value, method: &str, args: Vec<Value>) -> Value {
    match (t, method) {
        (Value::Module(module), _) => vx_module(module, method, args),
        (Value::Str(text), "startswith") => Value::Bool(text.starts_with(&vx_str_arg(&args, 0))),
        (Value::Str(text), "endswith") => Value::Bool(text.ends_with(&vx_str_arg(&args, 0))),
        (Value::Str(text), "find") => Value::Num(text.find(&vx_str_arg(&args, 0)).map(|i| i as f64).unwrap_or(-1.0)),
        (Value::Str(text), "count") => Value::Num(text.matches(&vx_str_arg(&args, 0)).count() as f64),
        (Value::Str(text), "title") => Value::Str(text.split_whitespace().map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
                None => String::new(),
            }
        }).collect::<Vec<_>>().join(" ")),
        (Value::Str(text), "capitalize") => {
            let mut chars = text.chars();
            Value::Str(match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
                None => String::new(),
            })
        }
        (Value::Str(text), "isdigit") => Value::Bool(!text.is_empty() && text.chars().all(|c| c.is_ascii_digit())),
        (Value::Str(text), "isalpha") => Value::Bool(!text.is_empty() && text.chars().all(|c| c.is_alphabetic())),
        (Value::Str(text), "zfill") => Value::Str(format!("{text:0>width$}", width = vx_num_arg(&args, 0) as usize)),
        (Value::Str(text), "center") => Value::Str(format!("{text:^width$}", width = vx_num_arg(&args, 0) as usize)),
        (Value::Array(items), "insert") => {
            let mut items = items.clone();
            let index = (vx_num_arg(&args, 0) as usize).min(items.len());
            items.insert(index, args.get(1).cloned().unwrap_or(Value::Nil));
            Value::Array(items)
        }
        (Value::Array(items), "remove") => {
            let mut items = items.clone();
            let target = vx_str_arg(&args, 0);
            if let Some(pos) = items.iter().position(|v| v.display() == target) { items.remove(pos); }
            Value::Array(items)
        }
        (Value::Array(items), "index") => Value::Num(items.iter().position(|v| v.display() == vx_str_arg(&args, 0)).map(|i| i as f64).unwrap_or(-1.0)),
        (Value::Array(items), "count") => Value::Num(items.iter().filter(|v| v.display() == vx_str_arg(&args, 0)).count() as f64),
        (Value::Array(items), "sort") => {
            let mut items = items.clone();
            items.sort_by(|a, b| a.num().partial_cmp(&b.num()).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.display().cmp(&b.display())));
            Value::Array(items)
        }
        (Value::Array(items), "reverse") => {
            let mut items = items.clone();
            items.reverse();
            Value::Array(items)
        }
        (Value::Array(items), "extend") => {
            let mut items = items.clone();
            items.extend(vx_list_arg(&args, 0));
            Value::Array(items)
        }
        (Value::Array(items), "copy") => Value::Array(items.clone()),
        (Value::Array(_), "clear") => Value::Array(Vec::new()),
        (Value::Dict(pairs), "items") => Value::Array(pairs.iter().map(|(k, v)| Value::Array(vec![Value::Str(k.clone()), v.clone()])).collect()),
        (Value::Dict(pairs), "update") => {
            let mut pairs = pairs.clone();
            if let Some(Value::Dict(other)) = args.first() {
                for (k, v) in other {
                    if let Some(slot) = pairs.iter_mut().find(|(key, _)| key == k) { slot.1 = v.clone(); }
                    else { pairs.push((k.clone(), v.clone())); }
                }
            }
            Value::Dict(pairs)
        }
        (Value::Dict(pairs), "pop") => {
            let key = vx_str_arg(&args, 0);
            pairs.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone()).unwrap_or_else(|| args.get(1).cloned().unwrap_or(Value::Nil))
        }
        (Value::Dict(pairs), "copy") => Value::Dict(pairs.clone()),
        (Value::File(path, _), "read_text") => Value::Str(std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))),
        (Value::File(path, _), "write_text") => {
            std::fs::write(path, vx_str_arg(&args, 0)).unwrap_or_else(|e| panic!("cannot write {path}: {e}"));
            Value::Nil
        }
        (Value::File(path, _), "exists") => Value::Bool(std::path::Path::new(path).exists()),
        _ => panic!("{} has no method '{method}'", t.display()),
    }
}
fn vx_module_extra(module: &str, method: &str, args: Vec<Value>) -> Value {
    match (module, method) {
        ("math", "sin") => Value::Num(vx_num_arg(&args, 0).sin()),
        ("math", "cos") => Value::Num(vx_num_arg(&args, 0).cos()),
        ("math", "tan") => Value::Num(vx_num_arg(&args, 0).tan()),
        ("math", "asin") => Value::Num(vx_num_arg(&args, 0).asin()),
        ("math", "acos") => Value::Num(vx_num_arg(&args, 0).acos()),
        ("math", "atan") => Value::Num(vx_num_arg(&args, 0).atan()),
        ("math", "log") => Value::Num(vx_num_arg(&args, 0).ln()),
        ("math", "log10") => Value::Num(vx_num_arg(&args, 0).log10()),
        ("math", "log2") => Value::Num(vx_num_arg(&args, 0).log2()),
        ("math", "exp") => Value::Num(vx_num_arg(&args, 0).exp()),
        ("math", "degrees") => Value::Num(vx_num_arg(&args, 0).to_degrees()),
        ("math", "radians") => Value::Num(vx_num_arg(&args, 0).to_radians()),
        ("math", "fabs") => Value::Num(vx_num_arg(&args, 0).abs()),
        ("math", "trunc") => Value::Num(vx_num_arg(&args, 0).trunc()),
        ("math", "hypot") => Value::Num(vx_num_arg(&args, 0).hypot(vx_num_arg(&args, 1))),
        ("math", "isqrt") => Value::Num(vx_num_arg(&args, 0).sqrt().floor()),
        ("math", "factorial") => Value::Num((1..=(vx_num_arg(&args, 0) as u64)).product::<u64>() as f64),
        ("math", "gcd") => {
            let (mut a, mut b) = (vx_num_arg(&args, 0) as i64, vx_num_arg(&args, 1) as i64);
            while b != 0 { let t = b; b = a % b; a = t; }
            Value::Num(a.abs() as f64)
        }
        ("math", "lcm") => {
            let (a, b) = (vx_num_arg(&args, 0) as i64, vx_num_arg(&args, 1) as i64);
            let (mut x, mut y) = (a, b);
            while y != 0 { let t = y; y = x % y; x = t; }
            Value::Num(if x == 0 { 0.0 } else { (a * b / x).abs() as f64 })
        }
        ("random", "random") => {
            let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(42);
            Value::Num((seed % 1_000_000) as f64 / 1_000_000.0)
        }
        ("random", "uniform") => {
            let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(42);
            let frac = (seed % 1_000_000) as f64 / 1_000_000.0;
            Value::Num(vx_num_arg(&args, 0) + frac * (vx_num_arg(&args, 1) - vx_num_arg(&args, 0)))
        }
        ("random", "shuffle") => {
            let mut items = vx_list_arg(&args, 0);
            let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as usize).unwrap_or(42);
            for i in (1..items.len()).rev() {
                let j = (seed + i * 2654435761) % (i + 1);
                items.swap(i, j);
            }
            Value::Array(items)
        }
        ("random", "sample") => {
            let items = vx_list_arg(&args, 0);
            let k = (vx_num_arg(&args, 1) as usize).min(items.len());
            Value::Array(items.into_iter().take(k).collect())
        }
        ("random", "seed") => Value::Nil,
        ("datetime", "now") | ("datetime", "today") => Value::Str(vx_now_string()),
        ("time", "strftime") | ("time", "ctime") => Value::Str(vx_now_string()),
        ("collections", "Counter") => {
            let mut pairs: Vec<(String, Value)> = Vec::new();
            for item in vx_list_arg(&args, 0) {
                let key = item.display();
                if let Some((_, count)) = pairs.iter_mut().find(|(k, _)| *k == key) {
                    if let Value::Num(n) = count { *n += 1.0; }
                } else {
                    pairs.push((key, Value::Num(1.0)));
                }
            }
            Value::Dict(pairs)
        }
        ("itertools", "chain") => {
            let mut out = Vec::new();
            for i in 0..args.len() { out.extend(vx_list_arg(&args, i)); }
            Value::Array(out)
        }
        ("itertools", "repeat") => Value::Array(vec![args.first().cloned().unwrap_or(Value::Nil); vx_num_arg(&args, 1) as usize]),
        ("itertools", "combinations") => {
            let items = vx_list_arg(&args, 0);
            let mut out = Vec::new();
            for i in 0..items.len() {
                for j in (i + 1)..items.len() {
                    out.push(Value::Array(vec![items[i].clone(), items[j].clone()]));
                }
            }
            Value::Array(out)
        }
        ("itertools", "permutations") => {
            let items = vx_list_arg(&args, 0);
            let mut out = Vec::new();
            for i in 0..items.len() {
                for j in 0..items.len() {
                    if i != j { out.push(Value::Array(vec![items[i].clone(), items[j].clone()])); }
                }
            }
            Value::Array(out)
        }
        ("re", "search") | ("re", "match") => Value::Bool(vx_str_arg(&args, 1).contains(&vx_str_arg(&args, 0))),
        ("re", "findall") => {
            let pattern = vx_str_arg(&args, 0);
            let text = vx_str_arg(&args, 1);
            let count = if pattern.is_empty() { 0 } else { text.matches(&pattern).count() };
            Value::Array(vec![Value::Str(pattern); count])
        }
        ("re", "sub") => Value::Str(vx_str_arg(&args, 2).replace(&vx_str_arg(&args, 0), &vx_str_arg(&args, 1))),
        ("re", "split") => Value::Array(vx_str_arg(&args, 1).split(&vx_str_arg(&args, 0)).map(|s| Value::Str(s.to_string())).collect()),
        ("base64", "b64encode") | ("base64", "encode") => Value::Str(vx_b64_encode(&vx_str_arg(&args, 0))),
        ("base64", "b64decode") | ("base64", "decode") => Value::Str(vx_b64_decode(&vx_str_arg(&args, 0))),
        ("hashlib", "sha256") | ("hashlib", "md5") => {
            let mut hash: u64 = 0xcbf29ce484222325;
            for byte in vx_str_arg(&args, 0).bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            Value::Str(format!("{hash:016x}"))
        }
        ("csv", "parse") | ("csv", "reader") => Value::Array(vx_str_arg(&args, 0).lines().map(|line| {
            Value::Array(line.split(',').map(|cell| Value::Str(cell.trim().to_string())).collect())
        }).collect()),
        ("statistics", "mean") => {
            let items = vx_list_arg(&args, 0);
            let sum: f64 = items.iter().map(|v| v.num()).sum();
            Value::Num(if items.is_empty() { 0.0 } else { sum / items.len() as f64 })
        }
        ("statistics", "median") => {
            let mut nums: Vec<f64> = vx_list_arg(&args, 0).iter().map(|v| v.num()).collect();
            nums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            Value::Num(if nums.is_empty() { 0.0 } else if nums.len() % 2 == 1 { nums[nums.len() / 2] } else { (nums[nums.len() / 2 - 1] + nums[nums.len() / 2]) / 2.0 })
        }
        ("statistics", "mode") => {
            let items = vx_list_arg(&args, 0);
            let mut best = Value::Nil;
            let mut best_count = 0usize;
            for item in &items {
                let count = items.iter().filter(|v| v.display() == item.display()).count();
                if count > best_count { best_count = count; best = item.clone(); }
            }
            best
        }
        ("statistics", "stdev") | ("statistics", "variance") => {
            let nums: Vec<f64> = vx_list_arg(&args, 0).iter().map(|v| v.num()).collect();
            let mean = if nums.is_empty() { 0.0 } else { nums.iter().sum::<f64>() / nums.len() as f64 };
            let variance = if nums.is_empty() { 0.0 } else { nums.iter().map(|n| (n - mean).powi(2)).sum::<f64>() / nums.len() as f64 };
            Value::Num(if method == "stdev" { variance.sqrt() } else { variance })
        }
        ("os", "getenv") => Value::Str(std::env::var(vx_str_arg(&args, 0)).unwrap_or_default()),
        ("os", "mkdir") => {
            std::fs::create_dir_all(vx_str_arg(&args, 0)).unwrap_or_else(|e| panic!("mkdir failed: {e}"));
            Value::Nil
        }
        ("os", "remove") => {
            std::fs::remove_file(vx_str_arg(&args, 0)).unwrap_or_else(|e| panic!("remove failed: {e}"));
            Value::Nil
        }
        ("os.path", "exists") => Value::Bool(std::path::Path::new(&vx_str_arg(&args, 0)).exists()),
        ("os.path", "join") => Value::Str(args.iter().map(|a| a.display()).collect::<Vec<_>>().join("/")),
        ("os.path", "basename") => Value::Str(std::path::Path::new(&vx_str_arg(&args, 0)).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()),
        ("os.path", "dirname") => Value::Str(std::path::Path::new(&vx_str_arg(&args, 0)).parent().map(|s| s.display().to_string()).unwrap_or_default()),
        ("sys", "exit") => std::process::exit(vx_num_arg(&args, 0) as i32),
        ("requests", "get") => {
            let url = vx_str_arg(&args, 0);
            let output = std::process::Command::new("curl").args(["-sL", "--max-time", "20", &url]).output()
                .unwrap_or_else(|e| panic!("request failed: {e}"));
            Value::Str(String::from_utf8_lossy(&output.stdout).to_string())
        }
        ("pathlib", "Path") => Value::File(vx_str_arg(&args, 0), "path".into()),
        ("json", "loads") => vx_parse_json(&vx_str_arg(&args, 0)),

        ("ai", "matmul") => vx_from_matrix(ai::matmul(&vx_to_matrix(&args[0]), &vx_to_matrix(&args[1])).unwrap()),
        ("ai", "transpose") => vx_from_matrix(ai::transpose(&vx_to_matrix(&args[0]))),
        ("ai", "add") => vx_from_matrix(ai::add(&vx_to_matrix(&args[0]), &vx_to_matrix(&args[1])).unwrap()),
        ("ai", "scale") => vx_from_matrix(ai::scale(&vx_to_matrix(&args[0]), vx_num_arg(&args, 1))),
        ("ai", "relu") => vx_from_matrix(ai::relu(&vx_to_matrix(&args[0]))),
        ("ai", "sigmoid") => vx_from_matrix(ai::sigmoid(&vx_to_matrix(&args[0]))),
        ("ai", "tanh") => vx_from_matrix(ai::tanh_mat(&vx_to_matrix(&args[0]))),
        ("ai", "softmax") => vx_from_matrix(ai::softmax_rows(&vx_to_matrix(&args[0]))),
        ("ai", "linear") => vx_from_matrix(ai::linear(&vx_to_matrix(&args[0]), &vx_to_matrix(&args[1]), &vx_num_list(&args[2])).unwrap()),
        ("ai", "attention") => vx_from_matrix(ai::attention(&vx_to_matrix(&args[0]), &vx_to_matrix(&args[1]), &vx_to_matrix(&args[2])).unwrap()),
        ("ai", "mse") => Value::Num(ai::mse(&vx_to_matrix(&args[0]), &vx_to_matrix(&args[1]))),
        ("ai", "autograd") => { let (f, d) = ai::autograd_demo(vx_num_arg(&args, 0)); Value::Array(vec![Value::Num(f), Value::Num(d)]) }
        ("ai", "tokenize") => Value::Array(ai::word_tokenize(&vx_str_arg(&args, 0)).into_iter().map(Value::Str).collect()),
        ("ai", "large_vocab") => Value::Array(ai::large_char_vocab().into_iter().map(|c| Value::Str(c.to_string())).collect()),
        ("ai", "vocab") => Value::Array(ai::char_vocab(&vx_str_arg(&args, 0)).into_iter().map(|c| Value::Str(c.to_string())).collect()),
        ("ai", "encode") => { let vocab = ai::char_vocab(&vx_str_arg(&args, 1)); Value::Array(ai::encode(&vx_str_arg(&args, 0), &vocab).into_iter().map(Value::Num).collect()) }
        ("ai", "decode") => { let vocab = ai::char_vocab(&vx_str_arg(&args, 1)); Value::Str(ai::decode(&vx_num_list(&args[0]), &vocab)) }
        ("ai", "train_transformer") => { let cfg = ai::TransformerConfig { emb_dim: if args.len() > 2 { vx_num_arg(&args, 2) as usize } else { 32 }, heads: if args.len() > 3 { vx_num_arg(&args, 3) as usize } else { 4 }, layers: if args.len() > 4 { vx_num_arg(&args, 4) as usize } else { 2 }, context: if args.len() > 5 { vx_num_arg(&args, 5) as usize } else { 16 } }; let (id, params, loss) = ai::train_transformer_config(&vx_str_arg(&args, 0), vx_num_arg(&args, 1) as usize, cfg); Value::Array(vec![Value::Num(id as f64), Value::Num(params as f64), Value::Num(loss)]) }
        ("ai", "generate") => Value::Str(ai::generate(vx_num_arg(&args, 0) as usize, &vx_str_arg(&args, 1), vx_num_arg(&args, 2) as usize, if args.len() > 3 { vx_num_arg(&args, 3) } else { 0.8 }).unwrap()),
        ("ai", "model_info") => { let (params, loss, vocab, emb, heads, layers, ctx) = ai::model_info(vx_num_arg(&args, 0) as usize).unwrap(); Value::Array(vec![Value::Num(params as f64), Value::Num(loss), Value::Num(vocab as f64), Value::Num(emb as f64), Value::Num(heads as f64), Value::Num(layers as f64), Value::Num(ctx as f64)]) }

        ("ai", "load_dataset") => Value::Str(ai::load_dataset(&vx_str_arg(&args, 0)).unwrap()),
        ("ai", "clean_text") => Value::Str(ai::clean_text(&vx_str_arg(&args, 0))),
        ("ai", "dataset_stats") => { let (c, w, l, u) = ai::dataset_stats(&vx_str_arg(&args, 0)); Value::Array(vec![Value::Num(c as f64), Value::Num(w as f64), Value::Num(l as f64), Value::Num(u as f64)]) }
        ("ai", "split_dataset") => { let (train, test) = ai::split_dataset(&vx_str_arg(&args, 0), vx_num_arg(&args, 1)); Value::Array(vec![Value::Str(train), Value::Str(test)]) }
        ("ai", "batches") => Value::Array(ai::batches(&vx_str_arg(&args, 0), vx_num_arg(&args, 1) as usize).into_iter().map(Value::Str).collect()),
        ("ai", "save_model") => Value::Num(ai::save_model(vx_num_arg(&args, 0) as usize, &vx_str_arg(&args, 1)).unwrap() as f64),
        ("ai", "load_model") => Value::Num(ai::load_model(&vx_str_arg(&args, 0)).unwrap() as f64),
        ("ai", "train_distributed") => { let cfg = ai::TransformerConfig { emb_dim: if args.len() > 3 { vx_num_arg(&args, 3) as usize } else { 32 }, heads: if args.len() > 4 { vx_num_arg(&args, 4) as usize } else { 4 }, layers: if args.len() > 5 { vx_num_arg(&args, 5) as usize } else { 2 }, context: if args.len() > 6 { vx_num_arg(&args, 6) as usize } else { 16 } }; let (id, params, loss) = ai::train_distributed(&vx_str_arg(&args, 0), vx_num_arg(&args, 1) as usize, vx_num_arg(&args, 2) as usize, cfg); Value::Array(vec![Value::Num(id as f64), Value::Num(params as f64), Value::Num(loss)]) }

        ("ai", "broadcast_add") => vx_from_nd(&ai::broadcast_op(&vx_to_nd(&args[0]), &vx_to_nd(&args[1]), "add").unwrap()),
        ("ai", "broadcast_mul") => vx_from_nd(&ai::broadcast_op(&vx_to_nd(&args[0]), &vx_to_nd(&args[1]), "mul").unwrap()),
        ("ai", "batch_matmul") => vx_from_nd(&ai::batch_matmul(&vx_to_nd(&args[0]), &vx_to_nd(&args[1])).unwrap()),
        ("ai", "shape") => Value::Array(vx_to_nd(&args[0]).shape.into_iter().map(|n| Value::Num(n as f64)).collect()),
        ("ai", "softmax_nd") => vx_from_nd(&ai::softmax_nd(&vx_to_nd(&args[0]))),

        ("ai", "gradient_matmul") => { let (ga, gb) = ai::gradient_matmul(&vx_to_matrix(&args[0]), &vx_to_matrix(&args[1])).unwrap(); Value::Array(vec![vx_from_matrix(ga), vx_from_matrix(gb)]) }
        ("ai", "gradient_relu") => vx_from_matrix(ai::gradient_relu(&vx_to_matrix(&args[0]))),
        ("ai", "gradient_softmax") => vx_from_matrix(ai::gradient_softmax(&vx_to_matrix(&args[0]), &vx_to_matrix(&args[1]))),
        ("ai", "gradient_linear") => { let (gx, gw, gb) = ai::gradient_linear(&vx_to_matrix(&args[0]), &vx_to_matrix(&args[1]), &vx_num_list(&args[2])); Value::Array(vec![vx_from_matrix(gx), vx_from_matrix(gw), vx_from_matrix(gb)]) }

        ("ai", "clip_gradients") => vx_from_matrix(ai::clip_gradients(&vx_to_matrix(&args[0]), vx_num_arg(&args, 1))),
        ("ai", "gradient_check") => Value::Num(ai::gradient_check(&vx_to_matrix(&args[0]), &vx_to_matrix(&args[1]))),

        ("ai", "train_engine") => { let cfg = ai::TransformerConfig { emb_dim: if args.len() > 6 { vx_num_arg(&args, 6) as usize } else { 32 }, heads: if args.len() > 7 { vx_num_arg(&args, 7) as usize } else { 4 }, layers: if args.len() > 8 { vx_num_arg(&args, 8) as usize } else { 2 }, context: if args.len() > 9 { vx_num_arg(&args, 9) as usize } else { 64 } }; let lr = if args.len() > 4 { vx_num_arg(&args, 4) } else { 0.01 }; let wd = if args.len() > 5 { vx_num_arg(&args, 5) } else { 0.01 }; let (id, params, loss) = ai::train_engine_api(&vx_str_arg(&args, 0), vx_num_arg(&args, 1) as usize, if args.len() > 2 { vx_num_arg(&args, 2) as usize } else { 4 }, if args.len() > 3 { vx_num_arg(&args, 3) as usize } else { 2 }, lr, wd, cfg); Value::Array(vec![Value::Num(id as f64), Value::Num(params as f64), Value::Num(loss)]) }
        ("ai", "loss_history") => Value::Array(ai::loss_history(vx_num_arg(&args, 0) as usize).unwrap().into_iter().map(Value::Num).collect()),
        ("ai", "training_metrics") => Value::Array(ai::training_metrics(vx_num_arg(&args, 0) as usize).unwrap().into_iter().map(Value::Num).collect()),

        ("ai", "save_quantized") => Value::Num(ai::save_quantized(vx_num_arg(&args, 0) as usize, &vx_str_arg(&args, 1)) .unwrap() as f64),
        ("ai", "load_quantized") => Value::Num(ai::load_quantized(&vx_str_arg(&args, 0)).unwrap() as f64),
        ("ai", "export_weights") => Value::Num(ai::export_weights(vx_num_arg(&args, 0) as usize, &vx_str_arg(&args, 1)).unwrap() as f64),
        ("ai", "load_pretrained") => Value::Num(ai::load_pretrained(&vx_str_arg(&args, 0)).unwrap() as f64),
        ("ai", "generate_topk") => Value::Str(ai::generate_topk(vx_num_arg(&args, 0) as usize, &vx_str_arg(&args, 1), vx_num_arg(&args, 2) as usize, if args.len() > 3 { vx_num_arg(&args, 3) } else { 0.8 }, if args.len() > 4 { vx_num_arg(&args, 4) as usize } else { 10 }).unwrap()),
        ("ai", "device_info") => Value::Str(ai::device_info()),

        ("ai", "train_tokenizer") => { let (id, size) = ai::train_tokenizer(&vx_str_arg(&args, 0), if args.len() > 1 { vx_num_arg(&args, 1) as usize } else { 500 }); Value::Array(vec![Value::Num(id as f64), Value::Num(size as f64)]) }
        ("ai", "tokenizer_encode") => Value::Array(ai::tokenizer_encode(vx_num_arg(&args, 0) as usize, &vx_str_arg(&args, 1)).unwrap().into_iter().map(|n| Value::Num(n as f64)).collect()),
        ("ai", "tokenizer_decode") => Value::Str(ai::tokenizer_decode(vx_num_arg(&args, 0) as usize, &vx_num_list(&args[1]).into_iter().map(|n| n as usize).collect::<Vec<_>>()).unwrap()),
        ("ai", "tokenizer_tokens") => Value::Array(ai::tokenizer_tokens(vx_num_arg(&args, 0) as usize).unwrap().into_iter().map(Value::Str).collect()),
        ("ai", "save_tokenizer") => Value::Num(ai::save_tokenizer(vx_num_arg(&args, 0) as usize, &vx_str_arg(&args, 1)).unwrap() as f64),
        ("ai", "load_tokenizer") => Value::Num(ai::load_tokenizer(&vx_str_arg(&args, 0)).unwrap() as f64),
        ("ai", "train_engine_bpe") => { let cfg = ai::TransformerConfig { emb_dim: if args.len() > 8 { vx_num_arg(&args, 8) as usize } else { 32 }, heads: if args.len() > 9 { vx_num_arg(&args, 9) as usize } else { 4 }, layers: if args.len() > 10 { vx_num_arg(&args, 10) as usize } else { 2 }, context: if args.len() > 11 { vx_num_arg(&args, 11) as usize } else { 64 } }; let (id, params, loss) = ai::train_engine_bpe(&vx_str_arg(&args, 0), vx_num_arg(&args, 1) as usize, vx_num_arg(&args, 2) as usize, if args.len() > 3 { vx_num_arg(&args, 3) as usize } else { 4 }, if args.len() > 4 { vx_num_arg(&args, 4) as usize } else { 2 }, if args.len() > 5 { vx_num_arg(&args, 5) } else { 0.01 }, if args.len() > 6 { vx_num_arg(&args, 6) } else { 0.01 }, cfg).unwrap(); Value::Array(vec![Value::Num(id as f64), Value::Num(params as f64), Value::Num(loss)]) }
        ("ai", "generate_bpe") => Value::Str(ai::generate_bpe(vx_num_arg(&args, 0) as usize, vx_num_arg(&args, 1) as usize, &vx_str_arg(&args, 2), vx_num_arg(&args, 3) as usize, if args.len() > 4 { vx_num_arg(&args, 4) } else { 0.8 }).unwrap()),
        _ => panic!("module '{module}' has no function '{method}'"),
    }
}
"#;

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\t', "\\t")
}

struct Gen {
    functions: HashSet<String>,
    classes: HashSet<String>,
    in_function: bool,
    declared: HashSet<String>,
    imports: std::collections::HashMap<String, String>,
}

impl Gen {
    fn expr(&self, e: &Expr) -> String {
        match e {
            Expr::Num(n) => format!("Value::Num({n:?})"),
            Expr::Str(s) => format!("Value::Str(\"{}\".to_string())", esc(s)),
            Expr::Bool(b) => format!("Value::Bool({b})"),
            Expr::Var(name) => {
                if name == "__nil__" {
                    "Value::Nil".into()
                } else {
                    format!("v_{name}.clone()")
                }
            }
            Expr::Unary(op, inner) => match op.as_str() {
                "-" => format!("Value::Num(-({}).num())", self.expr(inner)),
                "!" => format!("Value::Bool(!({}).truthy())", self.expr(inner)),
                _ => "Value::Nil".into(),
            },
            Expr::Binary(l, op, r) => match op.as_str() {
                "&&" => format!("Value::Bool(({0}).truthy() && ({1}).truthy())", self.expr(l), self.expr(r)),
                "||" => format!("Value::Bool(({0}).truthy() || ({1}).truthy())", self.expr(l), self.expr(r)),
                "in" => format!("Value::Bool(vx_contains({}, {}))", self.expr(l), self.expr(r)),
                "not in" => format!("Value::Bool(!vx_contains({}, {}))", self.expr(l), self.expr(r)),
                "is" => format!("vx_bin(\"==\", {}, {})", self.expr(l), self.expr(r)),
                _ => format!("vx_bin(\"{op}\", {}, {})", self.expr(l), self.expr(r)),
            },
            Expr::Array(items) => {
                let parts: Vec<String> = items.iter().map(|i| self.expr(i)).collect();
                format!("Value::Array(vec![{}])", parts.join(", "))
            }
            Expr::Index(target, index) => {
                format!("vx_index({}, {})", self.expr(target), self.expr(index))
            }
            Expr::Dict(pairs) => {
                let parts: Vec<String> = pairs
                    .iter()
                    .map(|(k, v)| format!("(({}).display(), {})", self.expr(k), self.expr(v)))
                    .collect();
                format!("Value::Dict(vec![{}])", parts.join(", "))
            }
            Expr::Method(target, method, args) => {
                let arg_code: Vec<String> = args.iter().map(|a| self.expr(a)).collect();
                if let Expr::Var(module) = target.as_ref() {
                    if ["math", "random", "time", "json", "os", "sys", "string", "datetime", "collections", "itertools", "re", "base64", "csv", "statistics", "requests", "pathlib", "hashlib", "ai"].contains(&module.as_str()) {
                        return format!(
                            "vx_module(\"{module}\", \"{method}\", vec![{}])",
                            arg_code.join(", ")
                        );
                    }
                }
                format!("vx_dispatch({}, \"{method}\", vec![{}])", self.expr(target), arg_code.join(", "))
            }
            Expr::Attr(target, attr) => {
                format!("vx_get_attr({}, \"{attr}\")", self.expr(target))
            }
            Expr::Comprehension(body, var, iterable, cond) => {
                let cond_code = match cond {
                    Some(c) => format!(".filter(|vx_item| {{ let mut v_{var} = vx_item.clone(); ({}) .truthy() }})", self.expr(c)),
                    None => String::new(),
                };
                format!(
                    "Value::Array(vx_items({}).into_iter(){cond_code}.map(|vx_item| {{ let mut v_{var} = vx_item; {} }}).collect())",
                    self.expr(iterable),
                    self.expr(body)
                )
            }
            Expr::Lambda(params, body) => {
                let param_code: Vec<String> = params.iter().map(|p| format!("mut v_{p}: Value")).collect();
                format!("|{}| -> Value {{ {} }}", param_code.join(", "), self.expr(body))
            }
            Expr::Ternary(value, cond, other) => format!(
                "if ({}) .truthy() {{ {} }} else {{ {} }}",
                self.expr(cond),
                self.expr(value),
                self.expr(other)
            ),
            Expr::Slice(target, start, end) => {
                let start_code = start.as_ref().map(|e| self.expr(e)).unwrap_or("Value::Nil".into());
                let end_code = end.as_ref().map(|e| self.expr(e)).unwrap_or("Value::Nil".into());
                format!("vx_slice({}, {start_code}, {end_code})", self.expr(target))
            }
            Expr::Call(callee, args) => {
                let arg_code: Vec<String> = args.iter().map(|a| self.expr(a)).collect();
                if let Expr::Var(name) = callee.as_ref() {
                    if self.classes.contains(name) {
                        return format!("vx_new_{name}({})", arg_code.join(", "));
                    }
                    if self.functions.contains(name) {
                        return format!("vx_{name}({})", arg_code.join(", "));
                    }
                    if let Some(module) = self.imports.get(name) {
                        return format!(
                            "vx_module(\"{module}\", \"{name}\", vec![{}])",
                            arg_code.join(", ")
                        );
                    }
                    return match name.as_str() {
                        "print" => format!("vx_print(vec![{}])", arg_code.join(", ")),
                        "len" => format!("vx_len({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "str" => format!("vx_str({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "num" => format!("vx_num({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "range" => format!("vx_range(vec![{}])", arg_code.join(", ")),
                        "input" => format!("vx_input({})", arg_code.first().cloned().unwrap_or("Value::Str(String::new())".into())),
                        "type" => format!("vx_type({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "int" => format!("vx_int({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "float" => format!("vx_float({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "abs" => format!("Value::Num(({}) .num().abs())", arg_code.first().cloned().unwrap_or("Value::Num(0.0)".into())),
                        "sum" => format!("vx_sum({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "min" => format!("vx_minmax(\"min\", vec![{}])", arg_code.join(", ")),
                        "max" => format!("vx_minmax(\"max\", vec![{}])", arg_code.join(", ")),
                        "open" => format!("vx_open({}, {})",
                            arg_code.first().cloned().unwrap_or("Value::Nil".into()),
                            arg_code.get(1).cloned().unwrap_or("Value::Str(\"r\".to_string())".into())),
                        "sorted" => format!("vx_sorted({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "reversed" => format!("vx_reversed({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "enumerate" => format!("vx_enumerate({})", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "zip" => format!("vx_zip(vec![{}])", arg_code.join(", ")),
                        "bool" => format!("Value::Bool(({}) .truthy())", arg_code.first().cloned().unwrap_or("Value::Nil".into())),
                        "list" => format!("Value::Array(vx_items({}))", arg_code.first().cloned().unwrap_or("Value::Array(vec![])".into())),
                        "map" => format!(
                            "Value::Array(vx_items({}).into_iter().map({}).collect())",
                            arg_code.get(1).cloned().unwrap_or("Value::Nil".into()),
                            arg_code.first().cloned().unwrap_or("|x: Value| x".into())
                        ),
                        "filter" => format!(
                            "Value::Array(vx_items({}).into_iter().filter(|vx_item| ({}) (vx_item.clone()).truthy()).collect())",
                            arg_code.get(1).cloned().unwrap_or("Value::Nil".into()),
                            arg_code.first().cloned().unwrap_or("|x: Value| Value::Bool(true)".into())
                        ),
                        "push" => {
                            // push(array_var, value) reassigns the variable; handled in stmt codegen.
                            // As a plain expression it returns the new array.
                            format!("vx_push({}, {})",
                                arg_code.first().cloned().unwrap_or("Value::Nil".into()),
                                arg_code.get(1).cloned().unwrap_or("Value::Nil".into()))
                        }
                        other => format!(
                            "vx_builtin(\"{other}\", vec![{}])",
                            arg_code.join(", ")
                        ),
                    };
                }
                "panic!(\"only named functions can be called in compiled Portex\")".into()
            }
        }
    }

    fn block(&mut self, stmts: &[Stmt], indent: usize, out: &mut String) {
        for stmt in stmts {
            self.stmt(stmt, indent, out);
        }
    }

    fn stmt(&mut self, stmt: &Stmt, indent: usize, out: &mut String) {
        let pad = "    ".repeat(indent);
        match stmt {
            Stmt::Let(name, e) => {
                self.declared.insert(name.clone());
                out.push_str(&format!("{pad}let mut v_{name} = {};\n", self.expr(e)));
            }
            Stmt::Assign(name, e) => {
                if self.declared.contains(name) {
                    out.push_str(&format!("{pad}v_{name} = {};\n", self.expr(e)));
                } else {
                    self.declared.insert(name.clone());
                    out.push_str(&format!("{pad}let mut v_{name} = {};\n", self.expr(e)));
                }
            }
            Stmt::FnDecl(_, _, _) => {
                // top-level functions are emitted separately; nested ones are interpreter-only
            }
            Stmt::If(cond, then, els) => {
                out.push_str(&format!("{pad}if ({ }).truthy() {{\n", self.expr(cond)));
                self.block(then, indent + 1, out);
                if let Some(els) = els {
                    out.push_str(&format!("{pad}}} else {{\n"));
                    self.block(els, indent + 1, out);
                }
                out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::While(cond, body) => {
                out.push_str(&format!("{pad}while ({ }).truthy() {{\n", self.expr(cond)));
                self.block(body, indent + 1, out);
                out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::For(name, iterable, body) => {
                out.push_str(&format!("{pad}for vx_item in vx_items({}) {{\n", self.expr(iterable)));
                self.declared.insert(name.clone());
                out.push_str(&format!("{pad}    let mut v_{name} = vx_item;\n"));
                self.block(body, indent + 1, out);
                out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::AssignIndex(name, index, value) => {
                out.push_str(&format!(
                    "{pad}v_{name} = vx_set_index(v_{name}.clone(), {}, {});\n",
                    self.expr(index),
                    self.expr(value)
                ));
            }
            Stmt::ClassDecl(_, _, _) => {}
            Stmt::Import(name, alias) => {
                let var = alias.clone().unwrap_or_else(|| name.clone());
                self.declared.insert(var.clone());
                out.push_str(&format!(
                    "{pad}let mut v_{var} = Value::Module(\"{name}\".to_string());\n"
                ));
            }
            Stmt::FromImport(_, _) => {}
            Stmt::AssignAttr(name, attr, value) => {
                out.push_str(&format!(
                    "{pad}v_{name} = vx_set_attr(v_{name}.clone(), \"{attr}\", {});\n",
                    self.expr(value)
                ));
            }
            Stmt::TryExcept(body, handler) => {
                out.push_str(&format!(
                    "{pad}let vx_try_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{\n"
                ));
                self.block(body, indent + 1, out);
                out.push_str(&format!("{pad}}}));\n"));
                out.push_str(&format!("{pad}if vx_try_result.is_err() {{\n"));
                self.block(handler, indent + 1, out);
                out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::Break => out.push_str(&format!("{pad}break;\n")),
            Stmt::Continue => out.push_str(&format!("{pad}continue;\n")),
            Stmt::Pass => {}
            Stmt::Yield(e) => {
                out.push_str(&format!("{pad}vx_yields.push({});\n", self.expr(e)));
            }
            Stmt::Raise(e) => {
                out.push_str(&format!("{pad}panic!(\"{{}}\", ({}).display());\n", self.expr(e)));
            }
            Stmt::Assert(e) => {
                out.push_str(&format!(
                    "{pad}if !({}).truthy() {{ panic!(\"assertion failed\"); }}\n",
                    self.expr(e)
                ));
            }
            Stmt::With(expr, name, body) => {
                self.declared.insert(name.clone());
                out.push_str(&format!("{pad}{{\n"));
                out.push_str(&format!("{pad}    let mut v_{name} = {};\n", self.expr(expr)));
                self.block(body, indent + 1, out);
                out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::Decorated(_, inner) => {
                // Decorators run in the interpreter; compiled mode keeps the function as-is.
                self.stmt(inner, indent, out);
            }
            Stmt::Return(e) => {
                if self.in_function {
                    out.push_str(&format!("{pad}return {};\n", self.expr(e)));
                } else {
                    out.push_str(&format!("{pad}return;\n"));
                }
            }
            Stmt::ExprStmt(e) => {
                // arr.append(x) as a statement must mutate arr
                if let Expr::Method(target, method, args) = e {
                    if let Expr::Var(arr) = target.as_ref() {
                        if method == "append" && args.len() == 1 {
                            out.push_str(&format!(
                                "{pad}v_{arr} = vx_push(v_{arr}.clone(), {});\n",
                                self.expr(&args[0])
                            ));
                            return;
                        }
                        if ["sort", "reverse", "extend", "insert", "remove", "clear", "update"]
                            .contains(&method.as_str())
                        {
                            let arg_code: Vec<String> =
                                args.iter().map(|a| self.expr(a)).collect();
                            out.push_str(&format!(
                                "{pad}v_{arr} = vx_dispatch(v_{arr}.clone(), \"{method}\", vec![{}]);\n",
                                arg_code.join(", ")
                            ));
                            return;
                        }
                    }
                }
                // push(arr, x) as a statement must mutate arr
                if let Expr::Call(callee, args) = e {
                    if let (Expr::Var(fname), Some(Expr::Var(arr))) = (callee.as_ref(), args.first()) {
                        if fname == "push" && args.len() == 2 {
                            out.push_str(&format!(
                                "{pad}v_{arr} = vx_push(v_{arr}.clone(), {});\n",
                                self.expr(&args[1])
                            ));
                            return;
                        }
                    }
                }
                out.push_str(&format!("{pad}let _ = {};\n", self.expr(e)));
            }
        }
    }
}

pub fn compile_to_rust(program: &[Stmt]) -> String {
    let mut functions = HashSet::new();
    let mut classes = HashSet::new();
    for stmt in program {
        match stmt {
            Stmt::FnDecl(name, _, _) => {
                functions.insert(name.clone());
            }
            Stmt::ClassDecl(name, _, _) => {
                classes.insert(name.clone());
            }
            _ => {}
        }
    }
    let mut out = String::from("#![allow(warnings)]\n// Generated by the Portex compiler (Rust backend). Do not edit.\n");
    out.push_str(RUNTIME);
    out.push_str("\nmod ai {\n");
    out.push_str(include_str!("ai.rs"));
    out.push_str("\n}\n");

    let mut imports: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for stmt in program {
        if let Stmt::FromImport(module, names) = stmt {
            for name in names {
                imports.insert(name.clone(), module.clone());
            }
        }
    }
    // user functions
    for stmt in program {
        if let Stmt::FnDecl(name, params, body) = stmt {
            let param_code: Vec<String> = params.iter().map(|p| format!("mut v_{p}: Value")).collect();
            out.push_str(&format!("fn vx_{name}({}) -> Value {{\n", param_code.join(", ")));
            let mut gen = Gen { functions: functions.clone(), in_function: true, declared: params.iter().cloned().collect(), classes: classes.clone(), imports: imports.clone() };
            let is_generator = format!("{body:?}").contains("Yield");
            if is_generator {
                out.push_str("    let mut vx_yields: Vec<Value> = Vec::new();\n");
            }
            gen.block(body, 1, &mut out);
            if is_generator {
                out.push_str("    Value::Array(vx_yields)\n}\n\n");
            } else {
                out.push_str("    Value::Nil\n}\n\n");
            }
        }
    }

    // class methods, constructors, and method dispatch
    let mut dispatch_arms = String::new();
    for stmt in program {
        if let Stmt::ClassDecl(class_name, parent, body) = stmt {
            let mut has_init = false;
            let mut init_params: Vec<String> = Vec::new();
            for method in body {
                if let Stmt::FnDecl(mname, params, mbody) = method {
                    if mname == "__init__" {
                        has_init = true;
                        init_params = params.iter().skip(1).cloned().collect();
                    }
                    let param_code: Vec<String> =
                        params.iter().map(|p| format!("mut v_{p}: Value")).collect();
                    out.push_str(&format!(
                        "fn vx_{class_name}_{mname}({}) -> Value {{\n",
                        param_code.join(", ")
                    ));
                    let mut gen = Gen {
                        functions: functions.clone(),
                        classes: classes.clone(),
                        in_function: true,
                        declared: params.iter().cloned().collect(),
                        imports: imports.clone(),
                    };
                    if format!("{mbody:?}").contains("Yield") {
                        out.push_str("    let mut vx_yields: Vec<Value> = Vec::new();\n");
                    }
                    gen.block(mbody, 1, &mut out);
                    if mname == "__init__" {
                        let self_name = params.first().cloned().unwrap_or_else(|| "self".into());
                        out.push_str(&format!("    v_{self_name}\n}}\n\n"));
                    } else {
                        out.push_str("    Value::Nil\n}\n\n");
                    }
                    if mname != "__init__" {
                        let call_args: Vec<String> = (0..params.len().saturating_sub(1))
                            .map(|i| format!("args[{i}].clone()"))
                            .collect();
                        let joined = if call_args.is_empty() {
                            "obj".to_string()
                        } else {
                            format!("obj, {}", call_args.join(", "))
                        };
                        dispatch_arms.push_str(&format!(
                            "        (\"{class_name}\", \"{mname}\") => vx_{class_name}_{mname}({joined}),\n"
                        ));
                    }
                }
            }
            if let Some(parent_name) = parent {
                for other in program {
                    if let Stmt::ClassDecl(other_name, _, other_body) = other {
                        if other_name == parent_name {
                            for method in other_body {
                                if let Stmt::FnDecl(mname, params, _) = method {
                                    let overridden = body.iter().any(|m| matches!(m, Stmt::FnDecl(n, _, _) if n == mname));
                                    if mname != "__init__" && !overridden {
                                        let call_args: Vec<String> = (0..params.len().saturating_sub(1))
                                            .map(|i| format!("args[{i}].clone()"))
                                            .collect();
                                        let joined = if call_args.is_empty() {
                                            "obj".to_string()
                                        } else {
                                            format!("obj, {}", call_args.join(", "))
                                        };
                                        dispatch_arms.push_str(&format!(
                                            "        (\"{class_name}\", \"{mname}\") => vx_{parent_name}_{mname}({joined}),\n"
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // inherit parent __init__ when the class has none
            let mut init_owner = class_name.clone();
            if !has_init {
                if let Some(parent_name) = parent {
                    for other in program {
                        if let Stmt::ClassDecl(other_name, _, other_body) = other {
                            if other_name == parent_name {
                                for method in other_body {
                                    if let Stmt::FnDecl(mname, params, _) = method {
                                        if mname == "__init__" {
                                            has_init = true;
                                            init_owner = parent_name.clone();
                                            init_params =
                                                params.iter().skip(1).cloned().collect();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let ctor_params: Vec<String> =
                init_params.iter().map(|p| format!("v_{p}: Value")).collect();
            out.push_str(&format!(
                "fn vx_new_{class_name}({}) -> Value {{\n",
                ctor_params.join(", ")
            ));
            out.push_str(&format!(
                "    let mut vx_self = Value::Object(\"{class_name}\".to_string(), std::collections::HashMap::new());\n"
            ));
            if has_init {
                let call_args: Vec<String> =
                    init_params.iter().map(|p| format!("v_{p}")).collect();
                let joined = if call_args.is_empty() {
                    "vx_self".to_string()
                } else {
                    format!("vx_self, {}", call_args.join(", "))
                };
                out.push_str(&format!(
                    "    vx_self = vx_{init_owner}___init__({joined});\n"
                ));
            }
            out.push_str("    vx_self\n}\n\n");
        }
    }
    out.push_str("fn vx_dispatch(obj: Value, method: &str, args: Vec<Value>) -> Value {\n");
    out.push_str("    if let Value::Object(class_name, _) = &obj {\n");
    out.push_str("        return match (class_name.as_str(), method) {\n");
    out.push_str(&dispatch_arms);
    out.push_str("            _ => panic!(\"object has no such method\"),\n");
    out.push_str("        };\n    }\n    vx_method(obj, method, args)\n}\n\n");

    out.push_str("fn main() {\n    std::panic::set_hook(Box::new(|_| {}));\n");
    let mut gen = Gen { functions, in_function: false, declared: HashSet::new(), classes: classes.clone(), imports: imports.clone() };
    gen.block(program, 1, &mut out);
    out.push_str("}\n");
    out
}

fn find_rustc() -> PathBuf {
    if let Ok(p) = std::env::var("RUSTC") {
        return PathBuf::from(p);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let local = Path::new(&home).join("workspace/tools/cargo/bin/rustc");
    if local.exists() {
        return local;
    }
    PathBuf::from("rustc")
}

pub fn build_native(program: &[Stmt], output: &Path) -> Result<(), String> {
    let rust_src = compile_to_rust(program);
    let tmp = std::env::temp_dir().join(format!("portex_build_{}.rs", std::process::id()));
    fs::write(&tmp, rust_src).map_err(|e| format!("cannot write generated Rust: {e}"))?;
    let status = Command::new(find_rustc())
        .arg("--edition=2021")
        .arg("-O")
        .arg(&tmp)
        .arg("-o")
        .arg(output)
        .status()
        .map_err(|e| format!("cannot run rustc (is Rust installed?): {e}"))?;
    let _ = fs::remove_file(&tmp);
    if status.success() {
        Ok(())
    } else {
        Err("rustc failed to compile the generated code".into())
    }
}
