// Portex AI library: tensors, matrix multiplication, neural network layers,
// automatic differentiation, a transformer architecture, a tokenizer, and
// model training + inference. Pure Rust, no external crates. This file is
// used by the interpreter AND embedded into compiled programs, so AI code
// behaves identically in both modes.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub type Matrix = Vec<Vec<f64>>;

// ---------------- Tensor operations ----------------
pub fn matmul(a: &Matrix, b: &Matrix) -> Result<Matrix, String> {
    if a.is_empty() || b.is_empty() || a[0].len() != b.len() {
        return Err(format!(
            "matmul shape mismatch: {}x{} times {}x{}",
            a.len(),
            a.first().map(|r| r.len()).unwrap_or(0),
            b.len(),
            b.first().map(|r| r.len()).unwrap_or(0)
        ));
    }
    let (rows, inner, cols) = (a.len(), b.len(), b[0].len());
    let mut out = vec![vec![0.0; cols]; rows];
    for i in 0..rows {
        for k in 0..inner {
            let aik = a[i][k];
            for j in 0..cols {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    Ok(out)
}

pub fn transpose(a: &Matrix) -> Matrix {
    if a.is_empty() {
        return Vec::new();
    }
    (0..a[0].len()).map(|j| a.iter().map(|row| row[j]).collect()).collect()
}

pub fn add(a: &Matrix, b: &Matrix) -> Result<Matrix, String> {
    if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.len() != y.len()) {
        return Err("tensor add shape mismatch".into());
    }
    Ok(a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(u, v)| u + v).collect()).collect())
}

pub fn scale(a: &Matrix, s: f64) -> Matrix {
    a.iter().map(|row| row.iter().map(|v| v * s).collect()).collect()
}

pub fn relu(a: &Matrix) -> Matrix {
    a.iter().map(|row| row.iter().map(|v| v.max(0.0)).collect()).collect()
}

pub fn sigmoid(a: &Matrix) -> Matrix {
    a.iter().map(|row| row.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect()).collect()
}

pub fn tanh_mat(a: &Matrix) -> Matrix {
    a.iter().map(|row| row.iter().map(|v| v.tanh()).collect()).collect()
}

pub fn softmax_rows(a: &Matrix) -> Matrix {
    a.iter()
        .map(|row| {
            let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row.iter().map(|v| (v - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            exps.iter().map(|v| v / sum).collect()
        })
        .collect()
}

/// Neural network linear (dense) layer: y = x * W + b
pub fn linear(x: &Matrix, w: &Matrix, b: &[f64]) -> Result<Matrix, String> {
    let mut out = matmul(x, w)?;
    for row in out.iter_mut() {
        for (j, v) in row.iter_mut().enumerate() {
            *v += b.get(j).copied().unwrap_or(0.0);
        }
    }
    Ok(out)
}

/// Scaled dot-product attention: softmax(Q K^T / sqrt(d)) V
pub fn attention(q: &Matrix, k: &Matrix, v: &Matrix) -> Result<Matrix, String> {
    let d = q.first().map(|r| r.len()).unwrap_or(1) as f64;
    let scores = scale(&matmul(q, &transpose(k))?, 1.0 / d.sqrt());
    matmul(&softmax_rows(&scores), v)
}

pub fn mse(predicted: &Matrix, target: &Matrix) -> f64 {
    let mut total = 0.0;
    let mut count = 0.0;
    for (p, t) in predicted.iter().zip(target) {
        for (u, v) in p.iter().zip(t) {
            total += (u - v) * (u - v);
            count += 1.0;
        }
    }
    if count == 0.0 { 0.0 } else { total / count }
}

// ---------------- Tokenizer ----------------
/// Character tokenizer: vocabulary is the sorted set of characters in text.
pub fn char_vocab(text: &str) -> Vec<char> {
    let mut chars: Vec<char> = text.chars().collect();
    chars.sort();
    chars.dedup();
    chars
}

/// Large character-level vocabulary: printable ASCII, whitespace, and the
/// Devanagari block (for Nepali/Hindi text), so models can handle far more
/// characters than only those seen in a small training text.
pub fn large_char_vocab() -> Vec<char> {
    let mut chars: Vec<char> = vec!['\n', '\t'];
    chars.extend((32u8..=126).map(|b| b as char));
    chars.extend((0x0900u32..=0x097F).filter_map(char::from_u32));
    chars.sort();
    chars.dedup();
    chars
}

pub fn encode(text: &str, vocab: &[char]) -> Vec<f64> {
    text.chars()
        .filter_map(|c| vocab.iter().position(|v| *v == c).map(|i| i as f64))
        .collect()
}

pub fn decode(ids: &[f64], vocab: &[char]) -> String {
    ids.iter().filter_map(|i| vocab.get(*i as usize)).collect()
}

/// Word tokenizer: splits text into word tokens.
pub fn word_tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

// ---------------- Automatic differentiation (scalar autograd) ----------------
#[derive(Clone)]
struct Node {
    data: f64,
    grad: f64,
    children: Vec<(Rc<RefCell<Node>>, f64)>, // (child, local derivative)
}

type Var = Rc<RefCell<Node>>;

fn var(data: f64) -> Var {
    Rc::new(RefCell::new(Node { data, grad: 0.0, children: Vec::new() }))
}
fn op(data: f64, children: Vec<(Var, f64)>) -> Var {
    Rc::new(RefCell::new(Node { data, grad: 0.0, children }))
}
fn vadd(a: &Var, b: &Var) -> Var {
    op(a.borrow().data + b.borrow().data, vec![(a.clone(), 1.0), (b.clone(), 1.0)])
}
fn vmul(a: &Var, b: &Var) -> Var {
    let (x, y) = (a.borrow().data, b.borrow().data);
    op(x * y, vec![(a.clone(), y), (b.clone(), x)])
}
fn vscale(a: &Var, s: f64) -> Var {
    op(a.borrow().data * s, vec![(a.clone(), s)])
}
fn vtanh(a: &Var) -> Var {
    let t = a.borrow().data.tanh();
    op(t, vec![(a.clone(), 1.0 - t * t)])
}
fn vexp(a: &Var) -> Var {
    let e = a.borrow().data.exp();
    op(e, vec![(a.clone(), e)])
}
fn vlog(a: &Var) -> Var {
    let x = a.borrow().data;
    op(x.ln(), vec![(a.clone(), 1.0 / x)])
}
fn vrelu(a: &Var) -> Var {
    let x = a.borrow().data;
    op(x.max(0.0), vec![(a.clone(), if x > 0.0 { 1.0 } else { 0.0 })])
}

fn vsum(items: Vec<Var>) -> Var {
    let data: f64 = items.iter().map(|v| v.borrow().data).sum();
    op(data, items.into_iter().map(|v| (v, 1.0)).collect())
}

fn backward(root: &Var) {
    fn topo(node: &Var, seen: &mut HashSet<usize>, order: &mut Vec<Var>) {
        let ptr = Rc::as_ptr(node) as usize;
        if !seen.insert(ptr) {
            return;
        }
        let children: Vec<Var> = node.borrow().children.iter().map(|(c, _)| c.clone()).collect();
        for child in children {
            topo(&child, seen, order);
        }
        order.push(node.clone());
    }
    let mut order = Vec::new();
    topo(root, &mut HashSet::new(), &mut order);
    root.borrow_mut().grad = 1.0;
    for node in order.iter().rev() {
        let (grad, children) = {
            let n = node.borrow();
            (n.grad, n.children.clone())
        };
        for (child, local) in children {
            child.borrow_mut().grad += grad * local;
        }
    }
}

/// Demonstrates autograd on f(x) = tanh(x*x + 3x): returns [f(x), f'(x)].
pub fn autograd_demo(x: f64) -> (f64, f64) {
    let xv = var(x);
    let inner = vadd(&vmul(&xv, &xv), &vscale(&xv, 3.0));
    let f = vtanh(&inner);
    backward(&f);
    let result = (f.borrow().data, xv.borrow().grad);
    result
}

// ---------------- Transformer model: training and inference ----------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % 1_000_000) as f64 / 1_000_000.0
    }
}

// ---------------- Core tensor engine (tensor autograd) ----------------
// Whole-matrix automatic differentiation, like PyTorch: every operation
// works on tensors at once instead of single numbers, so training is far
// faster than the scalar autograd above.
#[derive(Clone)]
enum TOp {
    Leaf,
    Matmul(TTensor, TTensor),
    Transpose(TTensor),
    Add(TTensor, TTensor),
    AddBias(TTensor, TTensor),
    Scale(TTensor, f64),
    Relu(TTensor),
    Softmax(TTensor),
    LayerNorm(TTensor, TTensor, TTensor),
    Gather(TTensor, Vec<usize>),
    SliceCols(TTensor, usize, usize),
    ConcatCols(Vec<TTensor>),
    CrossEntropy(TTensor, usize),
    Silu(TTensor),
    Mul(TTensor, TTensor),
}

struct TNode {
    data: Matrix,
    grad: Matrix,
    op: TOp,
}

type TTensor = Rc<RefCell<TNode>>;

fn zeros_like(m: &Matrix) -> Matrix {
    m.iter().map(|row| vec![0.0; row.len()]).collect()
}

fn tleaf(data: Matrix) -> TTensor {
    let grad = zeros_like(&data);
    Rc::new(RefCell::new(TNode { data, grad, op: TOp::Leaf }))
}

fn tnode(data: Matrix, op: TOp) -> TTensor {
    let grad = zeros_like(&data);
    Rc::new(RefCell::new(TNode { data, grad, op }))
}

fn tmatmul(a: &TTensor, b: &TTensor) -> TTensor {
    let data = matmul(&a.borrow().data, &b.borrow().data).unwrap();
    tnode(data, TOp::Matmul(a.clone(), b.clone()))
}

fn ttranspose(a: &TTensor) -> TTensor {
    let data = transpose(&a.borrow().data);
    tnode(data, TOp::Transpose(a.clone()))
}

fn tadd(a: &TTensor, b: &TTensor) -> TTensor {
    let data = add(&a.borrow().data, &b.borrow().data).unwrap();
    tnode(data, TOp::Add(a.clone(), b.clone()))
}

fn tadd_bias(a: &TTensor, bias: &TTensor) -> TTensor {
    let (x, b) = (&a.borrow().data, &bias.borrow().data);
    let data: Matrix = x
        .iter()
        .map(|row| row.iter().enumerate().map(|(j, v)| v + b[0][j]).collect())
        .collect();
    tnode(data, TOp::AddBias(a.clone(), bias.clone()))
}

fn tscale(a: &TTensor, s: f64) -> TTensor {
    let data = scale(&a.borrow().data, s);
    tnode(data, TOp::Scale(a.clone(), s))
}

fn trelu(a: &TTensor) -> TTensor {
    let data = relu(&a.borrow().data);
    tnode(data, TOp::Relu(a.clone()))
}

fn tsoftmax(a: &TTensor) -> TTensor {
    let data = softmax_rows(&a.borrow().data);
    tnode(data, TOp::Softmax(a.clone()))
}

fn tlayernorm(x: &TTensor, gain: &TTensor, bias: &TTensor) -> TTensor {
    let (xd, g, b) = (&x.borrow().data, &gain.borrow().data, &bias.borrow().data);
    let data: Matrix = xd
        .iter()
        .map(|row| {
            let n = row.len() as f64;
            let mean = row.iter().sum::<f64>() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
            let inv = 1.0 / (var + 1e-5).sqrt();
            row.iter()
                .enumerate()
                .map(|(j, v)| (v - mean) * inv * g[0][j] + b[0][j])
                .collect()
        })
        .collect();
    tnode(data, TOp::LayerNorm(x.clone(), gain.clone(), bias.clone()))
}

fn tgather(table: &TTensor, ids: &[usize]) -> TTensor {
    let data: Matrix = ids.iter().map(|id| table.borrow().data[*id].clone()).collect();
    tnode(data, TOp::Gather(table.clone(), ids.to_vec()))
}

fn tslice_cols(a: &TTensor, start: usize, end: usize) -> TTensor {
    let data: Matrix = a.borrow().data.iter().map(|row| row[start..end].to_vec()).collect();
    tnode(data, TOp::SliceCols(a.clone(), start, end))
}

fn tconcat_cols(parts: Vec<TTensor>) -> TTensor {
    let rows = parts[0].borrow().data.len();
    let data: Matrix = (0..rows)
        .map(|i| parts.iter().flat_map(|p| p.borrow().data[i].clone()).collect())
        .collect();
    tnode(data, TOp::ConcatCols(parts))
}

fn tsilu(a: &TTensor) -> TTensor {
    let data: Matrix = a.borrow().data.iter()
        .map(|row| row.iter().map(|v| v / (1.0 + (-v).exp())).collect())
        .collect();
    tnode(data, TOp::Silu(a.clone()))
}

fn tmul(a: &TTensor, b: &TTensor) -> TTensor {
    let data: Matrix = a.borrow().data.iter().zip(b.borrow().data.iter())
        .map(|(ra, rb)| ra.iter().zip(rb.iter()).map(|(x, y)| x * y).collect())
        .collect();
    tnode(data, TOp::Mul(a.clone(), b.clone()))
}

fn tcross_entropy(logits: &TTensor, target: usize) -> TTensor {
    let row = &logits.borrow().data[0];
    let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = row.iter().map(|v| (v - max).exp()).sum();
    let loss = (max + sum.ln()) - row[target];
    tnode(vec![vec![loss]], TOp::CrossEntropy(logits.clone(), target))
}

fn accumulate(tensor: &TTensor, grad: &Matrix) {
    let mut node = tensor.borrow_mut();
    for (i, row) in grad.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            node.grad[i][j] += v;
        }
    }
}

fn tbackward(root: &TTensor) {
    fn topo(node: &TTensor, seen: &mut HashSet<usize>, order: &mut Vec<TTensor>) {
        let ptr = Rc::as_ptr(node) as usize;
        if !seen.insert(ptr) {
            return;
        }
        let children: Vec<TTensor> = match &node.borrow().op {
            TOp::Leaf => Vec::new(),
            TOp::Matmul(a, b) | TOp::Add(a, b) | TOp::AddBias(a, b) | TOp::Mul(a, b) => vec![a.clone(), b.clone()],
            TOp::Transpose(a)
            | TOp::Scale(a, _)
            | TOp::Relu(a)
            | TOp::Softmax(a)
            | TOp::Gather(a, _)
            | TOp::SliceCols(a, _, _)
            | TOp::CrossEntropy(a, _)
            | TOp::Silu(a) => vec![a.clone()],
            TOp::LayerNorm(x, g, b) => vec![x.clone(), g.clone(), b.clone()],
            TOp::ConcatCols(parts) => parts.clone(),
        };
        for child in children {
            topo(&child, seen, order);
        }
        order.push(node.clone());
    }
    let mut order = Vec::new();
    topo(root, &mut HashSet::new(), &mut order);
    root.borrow_mut().grad = vec![vec![1.0]];
    for node in order.iter().rev() {
        let (grad, op) = {
            let n = node.borrow();
            (n.grad.clone(), n.op.clone())
        };
        match op {
            TOp::Leaf => {}
            TOp::Matmul(a, b) => {
                let ga = matmul(&grad, &transpose(&b.borrow().data)).unwrap();
                let gb = matmul(&transpose(&a.borrow().data), &grad).unwrap();
                accumulate(&a, &ga);
                accumulate(&b, &gb);
            }
            TOp::Transpose(a) => accumulate(&a, &transpose(&grad)),
            TOp::Add(a, b) => {
                accumulate(&a, &grad);
                accumulate(&b, &grad);
            }
            TOp::AddBias(a, bias) => {
                accumulate(&a, &grad);
                let cols = grad[0].len();
                let gb: Matrix = vec![(0..cols).map(|j| grad.iter().map(|row| row[j]).sum()).collect()];
                accumulate(&bias, &gb);
            }
            TOp::Scale(a, s) => accumulate(&a, &scale(&grad, s)),
            TOp::Relu(a) => {
                let ga: Matrix = a
                    .borrow()
                    .data
                    .iter()
                    .zip(&grad)
                    .map(|(row, grow)| {
                        row.iter().zip(grow).map(|(v, g)| if *v > 0.0 { *g } else { 0.0 }).collect()
                    })
                    .collect();
                accumulate(&a, &ga);
            }
            TOp::Softmax(a) => {
                let y = node.borrow().data.clone();
                let ga: Matrix = y
                    .iter()
                    .zip(&grad)
                    .map(|(row, grow)| {
                        let dot: f64 = row.iter().zip(grow).map(|(v, g)| v * g).sum();
                        row.iter().zip(grow).map(|(v, g)| v * (g - dot)).collect()
                    })
                    .collect();
                let _ = a;
                accumulate(&match &node.borrow().op {
                    TOp::Softmax(inner) => inner.clone(),
                    _ => unreachable!(),
                }, &ga);
            }
            TOp::LayerNorm(x, gain, bias) => {
                let (xd, g) = (x.borrow().data.clone(), gain.borrow().data.clone());
                let cols = xd[0].len();
                let mut gx = zeros_like(&xd);
                let mut ggain = vec![vec![0.0; cols]];
                let mut gbias = vec![vec![0.0; cols]];
                for i in 0..xd.len() {
                    let n = cols as f64;
                    let mean = xd[i].iter().sum::<f64>() / n;
                    let var = xd[i].iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
                    let inv = 1.0 / (var + 1e-5).sqrt();
                    let xhat: Vec<f64> = xd[i].iter().map(|v| (v - mean) * inv).collect();
                    let dxhat: Vec<f64> = grad[i].iter().enumerate().map(|(j, dy)| dy * g[0][j]).collect();
                    let sum_dxhat: f64 = dxhat.iter().sum();
                    let sum_dxhat_xhat: f64 = dxhat.iter().zip(&xhat).map(|(d, h)| d * h).sum();
                    for j in 0..cols {
                        gx[i][j] = inv / n * (n * dxhat[j] - sum_dxhat - xhat[j] * sum_dxhat_xhat);
                        ggain[0][j] += grad[i][j] * xhat[j];
                        gbias[0][j] += grad[i][j];
                    }
                }
                accumulate(&x, &gx);
                accumulate(&gain, &ggain);
                accumulate(&bias, &gbias);
            }
            TOp::Gather(table, ids) => {
                let mut gtable = zeros_like(&table.borrow().data);
                for (row, id) in grad.iter().zip(&ids) {
                    for (j, v) in row.iter().enumerate() {
                        gtable[*id][j] += v;
                    }
                }
                accumulate(&table, &gtable);
            }
            TOp::SliceCols(a, start, _end) => {
                let mut ga = zeros_like(&a.borrow().data);
                for (i, row) in grad.iter().enumerate() {
                    for (j, v) in row.iter().enumerate() {
                        ga[i][start + j] += v;
                    }
                }
                accumulate(&a, &ga);
            }
            TOp::ConcatCols(parts) => {
                let mut offset = 0;
                for part in &parts {
                    let width = part.borrow().data[0].len();
                    let gpart: Matrix = grad.iter().map(|row| row[offset..offset + width].to_vec()).collect();
                    accumulate(part, &gpart);
                    offset += width;
                }
            }
            TOp::Silu(a) => {
                let ga: Matrix = a.borrow().data.iter().zip(grad.iter())
                    .map(|(row, grow)| row.iter().zip(grow.iter()).map(|(v, g)| {
                        let sig = 1.0 / (1.0 + (-v).exp());
                        g * sig * (1.0 + v * (1.0 - sig))
                    }).collect())
                    .collect();
                accumulate(&a, &ga);
            }
            TOp::Mul(a, b) => {
                let ga: Matrix = b.borrow().data.iter().zip(grad.iter())
                    .map(|(row, grow)| row.iter().zip(grow.iter()).map(|(v, g)| v * g).collect())
                    .collect();
                let gb: Matrix = a.borrow().data.iter().zip(grad.iter())
                    .map(|(row, grow)| row.iter().zip(grow.iter()).map(|(v, g)| v * g).collect())
                    .collect();
                accumulate(&a, &ga);
                accumulate(&b, &gb);
            }
            TOp::CrossEntropy(logits, target) => {
                let row = logits.borrow().data[0].clone();
                let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = row.iter().map(|v| (v - max).exp()).collect();
                let sum: f64 = exps.iter().sum();
                let mut grow: Vec<f64> = exps.iter().map(|e| e / sum).collect();
                grow[target] -= 1.0;
                accumulate(&logits, &vec![grow]);
            }
        }
    }
}

pub struct TransformerConfig {
    pub emb_dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub context: usize,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        TransformerConfig { emb_dim: 32, heads: 4, layers: 2, context: 16 }
    }
}

struct Layer {
    wq: TTensor,
    wk: TTensor,
    wv: TTensor,
    wo: TTensor,
    w_gate: TTensor,
    w_up: TTensor,
    w_down: TTensor,
    ln1_g: TTensor,
    ln1_b: TTensor,
    ln2_g: TTensor,
    ln2_b: TTensor,
}

struct Transformer {
    vocab: Vec<String>,
    cfg: TransformerConfig,
    tok_emb: TTensor,
    pos_emb: TTensor,
    layers: Vec<Layer>,
    head: TTensor,
    loss: f64,
    loss_history: Vec<f64>,
}

impl Transformer {
    fn new(text: &str, cfg: TransformerConfig) -> Self {
        let mut vocab: Vec<String> = large_char_vocab().into_iter().map(|c| c.to_string()).collect();
        for c in text.chars() {
            let token = c.to_string();
            if !vocab.contains(&token) {
                vocab.push(token);
            }
        }
        Self::with_vocab(vocab, cfg)
    }

    fn with_vocab(vocab: Vec<String>, cfg: TransformerConfig) -> Self {
        let v = vocab.len();
        let emb = cfg.emb_dim;
        let hid = emb * 2;
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let mat = |rng: &mut Rng, rows: usize, cols: usize, s: f64| -> TTensor {
            tleaf((0..rows).map(|_| (0..cols).map(|_| (rng.next() * 2.0 - 1.0) * s).collect()).collect())
        };
        let vec_param = |values: Vec<f64>| tleaf(vec![values]);
        let mut layers = Vec::new();
        for _ in 0..cfg.layers {
            layers.push(Layer {
                wq: mat(&mut rng, emb, emb, 0.15),
                wk: mat(&mut rng, emb, emb, 0.15),
                wv: mat(&mut rng, emb, emb, 0.15),
                wo: mat(&mut rng, emb, emb, 0.15),
                w_gate: mat(&mut rng, emb, hid, 0.15),
                w_up: mat(&mut rng, emb, hid, 0.15),
                w_down: mat(&mut rng, hid, emb, 0.15),
                ln1_g: vec_param(vec![1.0; emb]),
                ln1_b: vec_param(vec![0.0; emb]),
                ln2_g: vec_param(vec![1.0; emb]),
                ln2_b: vec_param(vec![0.0; emb]),
            });
        }
        Transformer {
            tok_emb: mat(&mut rng, v, emb, 0.3),
            pos_emb: mat(&mut rng, cfg.context, emb, 0.1),
            head: mat(&mut rng, emb, v, 0.15),
            layers,
            vocab,
            cfg,
            loss: 0.0,
            loss_history: Vec::new(),
        }
    }

    fn params(&self) -> Vec<TTensor> {
        let mut out = vec![self.tok_emb.clone(), self.pos_emb.clone(), self.head.clone()];
        for layer in &self.layers {
            out.extend([
                layer.wq.clone(), layer.wk.clone(), layer.wv.clone(), layer.wo.clone(),
                layer.w_gate.clone(), layer.w_up.clone(), layer.w_down.clone(),
                layer.ln1_g.clone(), layer.ln1_b.clone(), layer.ln2_g.clone(), layer.ln2_b.clone(),
            ]);
        }
        out
    }

    fn param_count(&self) -> usize {
        self.params().iter().map(|p| p.borrow().data.iter().map(|r| r.len()).sum::<usize>()).sum()
    }

    fn flat_weights(&self) -> Vec<f64> {
        self.params().iter().flat_map(|p| p.borrow().data.iter().flatten().copied().collect::<Vec<_>>()).collect()
    }

    fn set_flat_weights(&self, weights: &[f64]) {
        let mut index = 0;
        for param in self.params() {
            let mut node = param.borrow_mut();
            for row in node.data.iter_mut() {
                for value in row.iter_mut() {
                    if index < weights.len() {
                        *value = weights[index];
                        index += 1;
                    }
                }
            }
        }
    }

    fn forward(&self, ids: &[usize]) -> TTensor {
        let emb = self.cfg.emb_dim;
        let heads = self.cfg.heads.max(1);
        let head_dim = (emb / heads).max(1);
        let positions: Vec<usize> = (0..ids.len()).collect();
        let mut xs = tadd(&tgather(&self.tok_emb, ids), &tgather(&self.pos_emb, &positions));
        for layer in &self.layers {
            let normed = tlayernorm(&xs, &layer.ln1_g, &layer.ln1_b);
            let q = tmatmul(&normed, &layer.wq);
            let k = tmatmul(&normed, &layer.wk);
            let v = tmatmul(&normed, &layer.wv);
            // Causal mask: 0 on/below diagonal, -1e9 above
            let t = ids.len();
            let mask = tleaf((0..t).map(|i| (0..t).map(|j| if j <= i { 0.0 } else { -1e9 }).collect()).collect());
            let mut head_outputs = Vec::new();
            for h in 0..heads {
                let (start, end) = (h * head_dim, (h + 1) * head_dim);
                let qh = tslice_cols(&q, start, end);
                let kh = tslice_cols(&k, start, end);
                let vh = tslice_cols(&v, start, end);
                let scores = tscale(&tmatmul(&qh, &ttranspose(&kh)), 1.0 / (head_dim as f64).sqrt());
                let weights = tsoftmax(&tadd(&scores, &mask));
                head_outputs.push(tmatmul(&weights, &vh));
            }
            let attn = if head_outputs.len() == 1 {
                head_outputs.into_iter().next().unwrap()
            } else {
                tconcat_cols(head_outputs)
            };
            xs = tadd(&xs, &tmatmul(&attn, &layer.wo));
            let normed = tlayernorm(&xs, &layer.ln2_g, &layer.ln2_b);
            // Modern SwiGLU feed-forward (LLaMA-style): silu(gate) * up, then down
            let gate = tsilu(&tmatmul(&normed, &layer.w_gate));
            let up = tmatmul(&normed, &layer.w_up);
            xs = tadd(&xs, &tmatmul(&tmul(&gate, &up), &layer.w_down));
        }
        // Logits for the last position only
        let last = tslice_cols(&ttranspose(&xs), ids.len() - 1, ids.len());
        tmatmul(&ttranspose(&last), &self.head)
    }

    fn train(&mut self, text: &str, steps: usize, lr: f64) {
        self.train_engine(text, steps, 1, 1, lr, 0.01);
    }

    /// LLM training engine: mini-batching, gradient accumulation,
    /// backpropagation through the tensor engine, AdamW optimizer
    /// (decoupled weight decay), and loss/metric tracking per step.
    fn train_engine(&mut self, text: &str, steps: usize, batch: usize, accum: usize, lr: f64, weight_decay: f64) {
        let ids: Vec<usize> = text
            .chars()
            .filter_map(|c| self.vocab.iter().position(|v| v.chars().count() == 1 && v.starts_with(c)))
            .collect();
        self.train_engine_ids(&ids, steps, batch, accum, lr, weight_decay);
    }

    fn train_engine_ids(&mut self, ids: &[usize], steps: usize, batch: usize, accum: usize, lr: f64, weight_decay: f64) {
        let ids: Vec<usize> = ids.to_vec();
        if ids.len() < 2 {
            return;
        }
        let batch = batch.max(1);
        let accum = accum.max(1);
        let params = self.params();
        let mut m: Vec<Matrix> = params.iter().map(|p| zeros_like(&p.borrow().data)).collect();
        let mut vv: Vec<Matrix> = params.iter().map(|p| zeros_like(&p.borrow().data)).collect();
        let mut rng = Rng(12345);
        self.loss_history.clear();
        for step in 1..=steps {
            // Zero gradients once, then accumulate over micro-batches
            for param in &params {
                let mut node = param.borrow_mut();
                node.grad = zeros_like(&node.data);
            }
            let mut step_loss = 0.0;
            let micro_batches = batch * accum;
            for _ in 0..micro_batches {
                let start = (rng.next() * (ids.len() - 1) as f64) as usize;
                let end = (start + self.cfg.context).min(ids.len() - 1);
                let logits = self.forward(&ids[start..end]);
                let loss = tcross_entropy(&logits, ids[end]);
                step_loss += loss.borrow().data[0][0] / micro_batches as f64;
                // Backpropagation: gradients accumulate into parameters
                tbackward(&loss);
            }
            self.loss = step_loss;
            self.loss_history.push(step_loss);
            // AdamW update with decoupled weight decay
            let (b1, b2, eps) = (0.9, 0.999, 1e-8);
            for (i, param) in params.iter().enumerate() {
                let mut node = param.borrow_mut();
                for r in 0..node.data.len() {
                    for c in 0..node.data[r].len() {
                        let g = (node.grad[r][c] / micro_batches as f64).clamp(-5.0, 5.0);
                        m[i][r][c] = b1 * m[i][r][c] + (1.0 - b1) * g;
                        vv[i][r][c] = b2 * vv[i][r][c] + (1.0 - b2) * g * g;
                        let m_hat = m[i][r][c] / (1.0 - b1.powi(step as i32));
                        let v_hat = vv[i][r][c] / (1.0 - b2.powi(step as i32));
                        node.data[r][c] -= lr * weight_decay * node.data[r][c];
                        node.data[r][c] -= lr * m_hat / (v_hat.sqrt() + eps);
                    }
                }
            }
        }
    }

    fn generate_ids(&self, prompt_ids: &[usize], count: usize, temperature: f64) -> Vec<usize> {
        let mut ids: Vec<usize> = prompt_ids.to_vec();
        if ids.is_empty() { ids.push(0); }
        let mut rng = Rng(987654321);
        let temp = if temperature <= 0.0 { 0.8 } else { temperature };
        for _ in 0..count {
            let start = ids.len().saturating_sub(self.cfg.context);
            let logits = self.forward(&ids[start..]);
            let values: Vec<f64> = logits.borrow().data[0].iter().map(|x| x / temp).collect();
            let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = values.iter().map(|x| (x - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let mut pick = rng.next() * sum;
            let mut chosen = 0;
            for (i, e) in exps.iter().enumerate() {
                pick -= e;
                if pick <= 0.0 { chosen = i; break; }
            }
            ids.push(chosen);
            if self.vocab.get(chosen).map(|t| t.as_str()) == Some("<EOS>") { break; }
        }
        ids
    }

    fn generate(&self, prompt: &str, count: usize, temperature: f64) -> String {
        let mut ids: Vec<usize> = prompt
            .chars()
            .filter_map(|c| self.vocab.iter().position(|v| v.chars().count() == 1 && v.starts_with(c)))
            .collect();
        if ids.is_empty() {
            ids.push(0);
        }
        let mut rng = Rng(987654321);
        let temp = if temperature <= 0.0 { 0.8 } else { temperature };
        for _ in 0..count {
            let start = ids.len().saturating_sub(self.cfg.context);
            let logits = self.forward(&ids[start..]);
            let values: Vec<f64> = logits.borrow().data[0].iter().map(|x| x / temp).collect();
            let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = values.iter().map(|x| (x - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let mut pick = rng.next() * sum;
            let mut chosen = 0;
            for (i, e) in exps.iter().enumerate() {
                pick -= e;
                if pick <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            ids.push(chosen);
        }
        ids.iter().filter_map(|i| self.vocab.get(*i)).cloned().collect::<Vec<_>>().join("")
    }
}

// Model registry so Portex code can hold a model by id number.
thread_local! {
    static MODELS: RefCell<HashMap<usize, Transformer>> = RefCell::new(HashMap::new());
    static NEXT_ID: RefCell<usize> = const { RefCell::new(1) };
}

/// Train a transformer language model on text. Returns [model_id, params, final_loss].
pub fn train_transformer(text: &str, steps: usize) -> (usize, usize, f64) {
    train_transformer_config(text, steps, TransformerConfig::default())
}

/// Train with a custom architecture: embedding dimension, attention heads,
/// transformer layers, and context length. Bigger = smarter but slower.
pub fn train_transformer_config(text: &str, steps: usize, cfg: TransformerConfig) -> (usize, usize, f64) {
    let mut model = Transformer::new(text, cfg);
    model.train(text, steps, 0.01);
    let params = model.param_count();
    let loss = model.loss;
    let id = NEXT_ID.with(|next| {
        let id = *next.borrow();
        *next.borrow_mut() += 1;
        id
    });
    MODELS.with(|models| models.borrow_mut().insert(id, model));
    (id, params, loss)
}

/// Inference: generate text continuing the prompt.
pub fn generate(id: usize, prompt: &str, count: usize, temperature: f64) -> Result<String, String> {
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&id).ok_or(format!("model {id} not found"))?;
        Ok(model.generate(prompt, count, temperature))
    })
}

/// Returns [parameters, loss, vocab_size, emb_dim, heads, layers, context].
pub fn model_info(id: usize) -> Result<(usize, f64, usize, usize, usize, usize, usize), String> {
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&id).ok_or(format!("model {id} not found"))?;
        Ok((model.param_count(), model.loss, model.vocab.len(), model.cfg.emb_dim, model.cfg.heads, model.cfg.layers, model.cfg.context))
    })
}

// ---------------- Large-scale dataset pipeline ----------------
/// Load a text dataset from a file (streamed by the OS, returned as text).
pub fn load_dataset(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("cannot load dataset {path}: {e}"))
}

/// Clean raw text: normalize whitespace, drop control characters.
pub fn clean_text(text: &str) -> String {
    let mut out = String::new();
    let mut last_space = false;
    for c in text.chars() {
        if c == '\n' {
            out.push('\n');
            last_space = false;
        } else if c.is_whitespace() {
            if !last_space {
                out.push(' ');
            }
            last_space = true;
        } else if !c.is_control() {
            out.push(c);
            last_space = false;
        }
    }
    out.trim().to_string()
}

/// Dataset statistics: [characters, words, lines, unique_characters].
pub fn dataset_stats(text: &str) -> (usize, usize, usize, usize) {
    (
        text.chars().count(),
        word_tokenize(text).len(),
        text.lines().count(),
        char_vocab(text).len(),
    )
}

/// Split a dataset into [train, test] by ratio (0.0-1.0 for train).
pub fn split_dataset(text: &str, train_ratio: f64) -> (String, String) {
    let chars: Vec<char> = text.chars().collect();
    let cut = ((chars.len() as f64) * train_ratio.clamp(0.0, 1.0)) as usize;
    (
        chars[..cut].iter().collect(),
        chars[cut..].iter().collect(),
    )
}

/// Chunk a dataset into fixed-size training sequences (batches of text).
pub fn batches(text: &str, chunk_size: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let size = chunk_size.max(1);
    chars.chunks(size).map(|c| c.iter().collect()).collect()
}

// ---------------- Production checkpoint save / load ----------------
fn register_model(model: Transformer) -> usize {
    let id = NEXT_ID.with(|next| {
        let id = *next.borrow();
        *next.borrow_mut() += 1;
        id
    });
    MODELS.with(|models| models.borrow_mut().insert(id, model));
    id
}

/// Save a model checkpoint: architecture, vocabulary, loss, and all weights.
pub fn save_model(id: usize, path: &str) -> Result<usize, String> {
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&id).ok_or(format!("model {id} not found"))?;
        let mut out = String::new();
        out.push_str("PORTEX-CHECKPOINT v1\n");
        out.push_str(&format!(
            "config {} {} {} {}\n",
            model.cfg.emb_dim, model.cfg.heads, model.cfg.layers, model.cfg.context
        ));
        out.push_str(&format!("loss {}\n", model.loss));
        let codes: Vec<String> = model.vocab.iter().map(|t| t.bytes().map(|b| format!("{b:02x}")).collect()).collect();
        out.push_str(&format!("tokens {}\n", codes.join(" ")));
        let weights: Vec<String> = model
            .flat_weights()
            .iter()
            .map(|w| format!("{w:.10}"))
            .collect();
        out.push_str(&format!("weights {}\n", weights.join(" ")));
        std::fs::write(path, &out).map_err(|e| format!("cannot save checkpoint {path}: {e}"))?;
        Ok(out.len())
    })
}

/// Load a checkpoint saved by save_model. Returns the new model id.
pub fn load_model(path: &str) -> Result<usize, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot load checkpoint {path}: {e}"))?;
    let mut lines = content.lines();
    if lines.next() != Some("PORTEX-CHECKPOINT v1") {
        return Err("not a Portex checkpoint file".into());
    }
    let mut cfg = TransformerConfig::default();
    let mut loss = 0.0;
    let mut vocab: Vec<String> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    for line in lines {
        if let Some(rest) = line.strip_prefix("config ") {
            let nums: Vec<usize> = rest.split_whitespace().filter_map(|n| n.parse().ok()).collect();
            if nums.len() == 4 {
                cfg = TransformerConfig { emb_dim: nums[0], heads: nums[1], layers: nums[2], context: nums[3] };
            }
        } else if let Some(rest) = line.strip_prefix("loss ") {
            loss = rest.trim().parse().unwrap_or(0.0);
        } else if let Some(rest) = line.strip_prefix("tokens ") {
            vocab = rest.split_whitespace().filter_map(|hex| {
                let bytes: Vec<u8> = (0..hex.len() / 2)
                    .filter_map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok())
                    .collect();
                String::from_utf8(bytes).ok()
            }).collect();
        } else if let Some(rest) = line.strip_prefix("vocab ") {
            // Old checkpoint format: vocabulary as character codes
            vocab = rest
                .split_whitespace()
                .filter_map(|n| n.parse::<u32>().ok())
                .filter_map(char::from_u32)
                .map(|c| c.to_string())
                .collect();
        } else if let Some(rest) = line.strip_prefix("weights ") {
            weights = rest.split_whitespace().filter_map(|n| n.parse().ok()).collect();
        }
    }
    if vocab.is_empty() || weights.is_empty() {
        return Err("checkpoint is missing vocabulary or weights".into());
    }
    let mut model = Transformer::with_vocab(vocab, cfg);
    // Rebuild embedding/head rows if vocabulary size differs from seed build.
    if model.param_count() != weights.len() {
        return Err(format!(
            "checkpoint weight count {} does not match architecture {}",
            weights.len(),
            model.param_count()
        ));
    }
    model.set_flat_weights(&weights);
    model.loss = loss;
    Ok(register_model(model))
}

// ---------------- Distributed training (data parallel) ----------------
/// Data-parallel distributed training: the dataset is split across worker
/// threads, each worker trains a replica of the model on its shard, and the
/// weights are averaged (federated averaging) into one final model.
/// Returns [model_id, parameters, average_worker_loss].
pub fn train_distributed(
    text: &str,
    steps: usize,
    workers: usize,
    cfg: TransformerConfig,
) -> (usize, usize, f64) {
    let workers = workers.max(1);
    let chars: Vec<char> = text.chars().collect();
    let shard_size = (chars.len() / workers).max(1);
    let shards: Vec<String> = (0..workers)
        .map(|i| {
            let start = (i * shard_size).min(chars.len());
            let end = if i + 1 == workers { chars.len() } else { ((i + 1) * shard_size).min(chars.len()) };
            let shard: String = chars[start..end].iter().collect();
            if shard.trim().is_empty() { text.to_string() } else { shard }
        })
        .collect();
    let results: Vec<(Vec<f64>, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = shards
            .iter()
            .map(|shard| {
                let cfg = TransformerConfig {
                    emb_dim: cfg.emb_dim,
                    heads: cfg.heads,
                    layers: cfg.layers,
                    context: cfg.context,
                };
                scope.spawn(move || {
                    let mut model = Transformer::new(shard, cfg);
                    model.train(shard, steps, 0.01);
                    let weights: Vec<f64> = model.flat_weights();
                    (weights, model.loss)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });
    let mut model = Transformer::new(text, TransformerConfig {
        emb_dim: cfg.emb_dim,
        heads: cfg.heads,
        layers: cfg.layers,
        context: cfg.context,
    });
    let avg_loss = if results.is_empty() {
        0.0
    } else {
        results.iter().map(|(_, l)| l).sum::<f64>() / results.len() as f64
    };
    let count = model.param_count();
    let averaged: Vec<f64> = (0..count)
        .map(|i| {
            let values: Vec<f64> = results
                .iter()
                .filter_map(|(weights, _)| weights.get(i).copied())
                .collect();
            if values.is_empty() { 0.0 } else { values.iter().sum::<f64>() / values.len() as f64 }
        })
        .collect();
    model.set_flat_weights(&averaged);
    model.loss = avg_loss;
    (register_model(model), count, avg_loss)
}

// ---------------- N-dimensional tensor engine (1D / 2D / 3D) ----------------
/// Flat-storage tensor with a shape: [n] is 1D, [r, c] is 2D, [b, r, c] is 3D.
/// Flat contiguous storage is cache-friendly and faster on CPU than nested
/// vectors. Operations support NumPy-style broadcasting and batching.
#[derive(Clone, Debug)]
pub struct TensorND {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

impl TensorND {
    pub fn new(shape: Vec<usize>, data: Vec<f64>) -> Result<Self, String> {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(format!("tensor shape {shape:?} needs {expected} values, got {}", data.len()));
        }
        Ok(TensorND { shape, data })
    }

    fn strides(&self) -> Vec<usize> {
        let mut strides = vec![1; self.shape.len()];
        for i in (0..self.shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * self.shape[i + 1];
        }
        strides
    }
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    let dims = a.len().max(b.len());
    let mut out = Vec::with_capacity(dims);
    for i in 0..dims {
        let da = if i < dims - a.len() { 1 } else { a[i - (dims - a.len())] };
        let db = if i < dims - b.len() { 1 } else { b[i - (dims - b.len())] };
        if da != db && da != 1 && db != 1 {
            return Err(format!("cannot broadcast shapes {a:?} and {b:?}"));
        }
        out.push(da.max(db));
    }
    Ok(out)
}

fn broadcast_index(tensor: &TensorND, out_shape: &[usize], out_index: &[usize]) -> usize {
    let offset = out_shape.len() - tensor.shape.len();
    let strides = tensor.strides();
    let mut index = 0;
    for (i, dim) in tensor.shape.iter().enumerate() {
        let coord = if *dim == 1 { 0 } else { out_index[offset + i] };
        index += coord * strides[i];
    }
    index
}

/// Element-wise operation with broadcasting across 1D/2D/3D tensors.
pub fn broadcast_op(a: &TensorND, b: &TensorND, op: &str) -> Result<TensorND, String> {
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    let total: usize = shape.iter().product();
    let mut data = Vec::with_capacity(total);
    let mut index = vec![0usize; shape.len()];
    for _ in 0..total {
        let va = a.data[broadcast_index(a, &shape, &index)];
        let vb = b.data[broadcast_index(b, &shape, &index)];
        data.push(match op {
            "add" => va + vb,
            "mul" => va * vb,
            "sub" => va - vb,
            _ => return Err(format!("unknown broadcast op {op}")),
        });
        for axis in (0..shape.len()).rev() {
            index[axis] += 1;
            if index[axis] < shape[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    Ok(TensorND { shape, data })
}

/// Batched matrix multiplication for 3D tensors: [batch, m, k] x [batch, k, n].
/// A 2D second operand is broadcast across the batch.
pub fn batch_matmul(a: &TensorND, b: &TensorND) -> Result<TensorND, String> {
    if a.shape.len() != 3 {
        return Err("batch_matmul first tensor must be 3D [batch, rows, inner]".into());
    }
    let (batch, rows, inner) = (a.shape[0], a.shape[1], a.shape[2]);
    let (b_batch, cols) = match b.shape.len() {
        3 => {
            if b.shape[0] != batch || b.shape[1] != inner {
                return Err(format!("batch_matmul shape mismatch {:?} x {:?}", a.shape, b.shape));
            }
            (batch, b.shape[2])
        }
        2 => {
            if b.shape[0] != inner {
                return Err(format!("batch_matmul shape mismatch {:?} x {:?}", a.shape, b.shape));
            }
            (1, b.shape[1])
        }
        _ => return Err("batch_matmul second tensor must be 2D or 3D".into()),
    };
    let mut data = vec![0.0; batch * rows * cols];
    for batch_i in 0..batch {
        let b_offset = if b_batch == 1 { 0 } else { batch_i * inner * cols };
        for i in 0..rows {
            for k in 0..inner {
                let aik = a.data[batch_i * rows * inner + i * inner + k];
                for j in 0..cols {
                    data[batch_i * rows * cols + i * cols + j] +=
                        aik * b.data[b_offset + k * cols + j];
                }
            }
        }
    }
    Ok(TensorND { shape: vec![batch, rows, cols], data })
}

/// Numerically stable softmax over the last axis of a 1D/2D/3D tensor
/// (subtracts the row maximum before exponentiating).
pub fn softmax_nd(tensor: &TensorND) -> TensorND {
    let cols = *tensor.shape.last().unwrap_or(&1);
    let mut data = tensor.data.clone();
    for row in data.chunks_mut(cols) {
        let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
    TensorND { shape: tensor.shape.clone(), data }
}

// ---------------- Gradient calculation for matrices ----------------
fn tsum(a: &TTensor) -> TTensor {
    let total: f64 = a.borrow().data.iter().flatten().sum();
    // Sum is scale-by-1 through a ones matrix product shape trick:
    // use CrossEntropy-free direct node via Scale on a 1x1 reduction.
    let reduced = tleaf(vec![vec![total]]);
    // Attach gradient flow by storing the source in a Gather-free way:
    // we instead build the graph with matmul against ones.
    let rows = a.borrow().data.len();
    let cols = a.borrow().data[0].len();
    let ones_col = tleaf(vec![vec![1.0]; cols]);
    let ones_row = tleaf(vec![vec![1.0; rows]]);
    let _ = reduced;
    tmatmul(&ones_row, &tmatmul(a, &ones_col))
}

/// Gradients of loss = sum(A @ B) with respect to A and B.
pub fn gradient_matmul(a: &Matrix, b: &Matrix) -> Result<(Matrix, Matrix), String> {
    let ta = tleaf(a.clone());
    let tb = tleaf(b.clone());
    let loss = tsum(&tmatmul(&ta, &tb));
    tbackward(&loss);
    let result = (ta.borrow().grad.clone(), tb.borrow().grad.clone());
    Ok(result)
}

/// Gradient of loss = sum(relu(A)) with respect to A.
pub fn gradient_relu(a: &Matrix) -> Matrix {
    let ta = tleaf(a.clone());
    let loss = tsum(&trelu(&ta));
    tbackward(&loss);
    let result = ta.borrow().grad.clone();
    result
}

/// Gradient of loss = sum(softmax(A) * W) with respect to A (W same shape).
pub fn gradient_softmax(a: &Matrix, w: &Matrix) -> Matrix {
    let ta = tleaf(a.clone());
    let tw = tleaf(w.clone());
    // element-wise product via broadcast-free manual node: use matmul with
    // diagonal trick is wasteful; use AddBias-free approach with Scale rows.
    let softmaxed = tsoftmax(&ta);
    let mut total = tleaf(vec![vec![0.0]]);
    for i in 0..a.len() {
        let row = tslice_cols(&ttranspose(&softmaxed), i, i + 1);
        let wrow = tleaf(vec![w[i].clone()]);
        let term = tmatmul(&wrow, &row);
        total = tadd(&total, &term);
    }
    let _ = tw;
    tbackward(&total);
    let result = ta.borrow().grad.clone();
    result
}

/// Gradients of loss = sum(linear(X, W, b)) with respect to X, W, and b.
pub fn gradient_linear(x: &Matrix, w: &Matrix, b: &[f64]) -> (Matrix, Matrix, Matrix) {
    let tx = tleaf(x.clone());
    let tw = tleaf(w.clone());
    let tb = tleaf(vec![b.to_vec()]);
    let loss = tsum(&tadd_bias(&tmatmul(&tx, &tw), &tb));
    tbackward(&loss);
    let result = (tx.borrow().grad.clone(), tw.borrow().grad.clone(), tb.borrow().grad.clone());
    result
}

/// Gradient clipping by global norm, used to keep training stable.
/// Returns the clipped matrix; if the norm is within max_norm it is unchanged.
pub fn clip_gradients(grad: &Matrix, max_norm: f64) -> Matrix {
    let norm: f64 = grad.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= max_norm || norm == 0.0 {
        grad.clone()
    } else {
        scale(grad, max_norm / norm)
    }
}

/// Numerical gradient check for matmul: compares analytic gradients against
/// finite differences. Returns the largest absolute difference (near 0 = correct).
pub fn gradient_check(a: &Matrix, b: &Matrix) -> f64 {
    let (analytic, _) = gradient_matmul(a, b).unwrap();
    let eps = 1e-6;
    let loss = |m: &Matrix| -> f64 {
        matmul(m, b).unwrap().iter().flatten().sum()
    };
    let mut max_diff = 0.0f64;
    for i in 0..a.len() {
        for j in 0..a[i].len() {
            let mut plus = a.clone();
            plus[i][j] += eps;
            let mut minus = a.clone();
            minus[i][j] -= eps;
            let numeric = (loss(&plus) - loss(&minus)) / (2.0 * eps);
            max_diff = max_diff.max((numeric - analytic[i][j]).abs());
        }
    }
    max_diff
}

/// Full LLM training engine entry point.
/// train_engine(text, steps, batch_size, grad_accum_steps, lr, weight_decay)
/// Returns [model_id, parameters, final_loss] and records loss history.
pub fn train_engine_api(
    text: &str,
    steps: usize,
    batch: usize,
    accum: usize,
    lr: f64,
    weight_decay: f64,
    cfg: TransformerConfig,
) -> (usize, usize, f64) {
    let mut model = Transformer::new(text, cfg);
    model.train_engine(text, steps, batch, accum, lr, weight_decay);
    let params = model.param_count();
    let loss = model.loss;
    (register_model(model), params, loss)
}

/// Training metrics: loss at every step of the last training run.
pub fn loss_history(id: usize) -> Result<Vec<f64>, String> {
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&id).ok_or(format!("model {id} not found"))?;
        Ok(model.loss_history.clone())
    })
}

/// Summary metrics: [first_loss, last_loss, best_loss, average_loss, steps]
pub fn training_metrics(id: usize) -> Result<Vec<f64>, String> {
    let history = loss_history(id)?;
    if history.is_empty() {
        return Ok(vec![0.0, 0.0, 0.0, 0.0, 0.0]);
    }
    let first = history[0];
    let last = *history.last().unwrap();
    let best = history.iter().cloned().fold(f64::INFINITY, f64::min);
    let avg = history.iter().sum::<f64>() / history.len() as f64;
    Ok(vec![first, last, best, avg, history.len() as f64])
}

// ---------------- Quantized models + efficient inference ----------------
/// Save an INT8-quantized checkpoint: each weight becomes 1 byte instead of
/// ~13 bytes of text, roughly 10x smaller, with tiny accuracy loss.
/// Format: header, config, loss, vocab, scale, then hex-encoded int8 weights.
pub fn save_quantized(id: usize, path: &str) -> Result<usize, String> {
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&id).ok_or(format!("model {id} not found"))?;
        let weights = model.flat_weights();
        let max_abs = weights.iter().map(|w| w.abs()).fold(0.0f64, f64::max).max(1e-9);
        let scale = max_abs / 127.0;
        let mut out = String::new();
        out.push_str("PORTEX-QUANTIZED v1\n");
        out.push_str(&format!("config {} {} {} {}\n", model.cfg.emb_dim, model.cfg.heads, model.cfg.layers, model.cfg.context));
        out.push_str(&format!("loss {}\n", model.loss));
        let codes: Vec<String> = model.vocab.iter().map(|t| t.bytes().map(|b| format!("{b:02x}")).collect()).collect();
        out.push_str(&format!("tokens {}\n", codes.join(" ")));
        out.push_str(&format!("scale {scale:.12}\n"));
        out.push_str("weights ");
        for w in &weights {
            let q = (w / scale).round().clamp(-127.0, 127.0) as i8;
            out.push_str(&format!("{:02x}", q as u8));
        }
        out.push('\n');
        std::fs::write(path, &out).map_err(|e| format!("cannot save quantized checkpoint {path}: {e}"))?;
        Ok(out.len())
    })
}

/// Load an INT8-quantized checkpoint saved by save_quantized.
pub fn load_quantized(path: &str) -> Result<usize, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot load quantized checkpoint {path}: {e}"))?;
    let mut lines = content.lines();
    if lines.next() != Some("PORTEX-QUANTIZED v1") {
        return Err("not a Portex quantized checkpoint file".into());
    }
    let mut cfg = TransformerConfig::default();
    let mut loss = 0.0;
    let mut vocab: Vec<String> = Vec::new();
    let mut scale = 1.0;
    let mut weights: Vec<f64> = Vec::new();
    for line in lines {
        if let Some(rest) = line.strip_prefix("config ") {
            let nums: Vec<usize> = rest.split_whitespace().filter_map(|n| n.parse().ok()).collect();
            if nums.len() == 4 {
                cfg = TransformerConfig { emb_dim: nums[0], heads: nums[1], layers: nums[2], context: nums[3] };
            }
        } else if let Some(rest) = line.strip_prefix("loss ") {
            loss = rest.trim().parse().unwrap_or(0.0);
        } else if let Some(rest) = line.strip_prefix("tokens ") {
            vocab = rest.split_whitespace().filter_map(|hex| {
                let bytes: Vec<u8> = (0..hex.len() / 2)
                    .filter_map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok())
                    .collect();
                String::from_utf8(bytes).ok()
            }).collect();
        } else if let Some(rest) = line.strip_prefix("vocab ") {
            vocab = rest.split_whitespace().filter_map(|n| n.parse::<u32>().ok()).filter_map(char::from_u32).map(|c| c.to_string()).collect();
        } else if let Some(rest) = line.strip_prefix("scale ") {
            scale = rest.trim().parse().unwrap_or(1.0);
        } else if let Some(rest) = line.strip_prefix("weights ") {
            let hex = rest.trim();
            weights = (0..hex.len() / 2)
                .filter_map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok())
                .map(|b| b as i8 as f64 * scale)
                .collect();
        }
    }
    if vocab.is_empty() || weights.is_empty() {
        return Err("quantized checkpoint is missing vocabulary or weights".into());
    }
    let mut model = Transformer::with_vocab(vocab, cfg);
    if model.param_count() != weights.len() {
        return Err(format!("quantized weight count {} does not match architecture {}", weights.len(), model.param_count()));
    }
    model.set_flat_weights(&weights);
    model.loss = loss;
    Ok(register_model(model))
}

/// Export pretrained weights as JSON so other tools can load them.
pub fn export_weights(id: usize, path: &str) -> Result<usize, String> {
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&id).ok_or(format!("model {id} not found"))?;
        let weights: Vec<String> = model.flat_weights().iter().map(|w| format!("{w:.8}")).collect();
        let vocab: Vec<String> = model.vocab.iter().map(|t| format!("\"{}\"", t.bytes().map(|b| format!("{b:02x}")).collect::<String>())).collect();
        let json = format!(
            "{{\"format\":\"portex-weights\",\"version\":1,\"config\":{{\"emb_dim\":{},\"heads\":{},\"layers\":{},\"context\":{}}},\"loss\":{},\"vocab\":[{}],\"weights\":[{}]}}",
            model.cfg.emb_dim, model.cfg.heads, model.cfg.layers, model.cfg.context,
            model.loss, vocab.join(","), weights.join(",")
        );
        std::fs::write(path, &json).map_err(|e| format!("cannot export weights {path}: {e}"))?;
        Ok(json.len())
    })
}

/// Load compatible pretrained weights exported by export_weights (JSON).
pub fn load_pretrained(path: &str) -> Result<usize, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot load pretrained weights {path}: {e}"))?;
    if !content.contains("\"portex-weights\"") {
        return Err("not a Portex pretrained weights file".into());
    }
    let grab = |key: &str| -> f64 {
        content.split(&format!("\"{key}\":")).nth(1)
            .and_then(|rest| rest.trim_start().split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-')).next())
            .and_then(|n| n.parse().ok()).unwrap_or(0.0)
    };
    let cfg = TransformerConfig {
        emb_dim: grab("emb_dim") as usize,
        heads: grab("heads") as usize,
        layers: grab("layers") as usize,
        context: grab("context") as usize,
    };
    let array = |key: &str| -> Vec<f64> {
        content.split(&format!("\"{key}\":[")).nth(1)
            .and_then(|rest| rest.split(']').next())
            .map(|inside| inside.split(',').filter_map(|n| n.trim().parse().ok()).collect())
            .unwrap_or_default()
    };
    let vocab: Vec<String> = {
        let hex_tokens: Vec<String> = content.split("\"vocab\":[\"").nth(1)
            .and_then(|rest| rest.split(']').next())
            .map(|inside| inside.split(',').filter_map(|t| {
                let hex = t.trim().trim_matches('"');
                let bytes: Vec<u8> = (0..hex.len() / 2)
                    .filter_map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok())
                    .collect();
                String::from_utf8(bytes).ok()
            }).collect())
            .unwrap_or_default();
        if hex_tokens.is_empty() {
            // Old format: vocabulary as character codes
            array("vocab").into_iter().filter_map(|n| char::from_u32(n as u32)).map(|c| c.to_string()).collect()
        } else { hex_tokens }
    };
    let weights = array("weights");
    if vocab.is_empty() || weights.is_empty() || cfg.emb_dim == 0 {
        return Err("pretrained weights file is incomplete".into());
    }
    let mut model = Transformer::with_vocab(vocab, cfg);
    if model.param_count() != weights.len() {
        return Err(format!("pretrained weight count {} does not match architecture {}", weights.len(), model.param_count()));
    }
    model.set_flat_weights(&weights);
    model.loss = grab("loss");
    Ok(register_model(model))
}

/// Efficient inference: top-k sampling with repetition penalty.
/// Only the k most likely next characters are considered, and characters
/// already generated are penalized, giving cleaner, faster-decoding text.
pub fn generate_topk(id: usize, prompt: &str, count: usize, temperature: f64, top_k: usize) -> Result<String, String> {
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&id).ok_or(format!("model {id} not found"))?;
        let mut ids: Vec<usize> = prompt.chars().filter_map(|c| model.vocab.iter().position(|v| v.chars().count() == 1 && v.starts_with(c))).collect();
        if ids.is_empty() { ids.push(0); }
        let mut rng = Rng(246813579);
        let temp = if temperature <= 0.0 { 0.8 } else { temperature };
        let k = top_k.max(1);
        for _ in 0..count {
            let start = ids.len().saturating_sub(model.cfg.context);
            let logits = model.forward(&ids[start..]);
            let mut scored: Vec<(usize, f64)> = logits.borrow().data[0].iter().enumerate()
                .map(|(i, v)| {
                    let penalty = if ids.contains(&i) { 0.5 } else { 0.0 };
                    (i, v / temp - penalty)
                }).collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scored.truncate(k);
            let max = scored[0].1;
            let exps: Vec<f64> = scored.iter().map(|(_, v)| (v - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let mut pick = rng.next() * sum;
            let mut chosen = scored[0].0;
            for (idx, e) in exps.iter().enumerate() {
                pick -= e;
                if pick <= 0.0 { chosen = scored[idx].0; break; }
            }
            ids.push(chosen);
        }
        Ok(ids.iter().filter_map(|i| model.vocab.get(*i)).cloned().collect::<Vec<_>>().join(""))
    })
}

/// What compute device is available. Portex runs on CPU today;
/// GPU acceleration needs a CUDA/Metal backend (explored, not built yet).
pub fn device_info() -> String {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    format!("cpu ({cores} cores) - gpu backend not built yet")
}

// ---------------- Byte Pair Encoding (BPE) tokenizer ----------------
/// Special tokens always at the start of the vocabulary.
pub const BOS: &str = "<BOS>";
pub const EOS: &str = "<EOS>";
pub const UNK: &str = "<UNK>";

#[derive(Clone)]
pub struct BpeTokenizer {
    pub tokens: Vec<String>,          // id -> token text
    pub merges: Vec<(String, String)>, // merge rules in learned order
}

impl BpeTokenizer {
    /// Train BPE vocabulary on text until vocab_size tokens (or no pairs left).
    pub fn train(text: &str, vocab_size: usize) -> Self {
        let mut tokens: Vec<String> = vec![BOS.into(), EOS.into(), UNK.into()];
        let mut words: Vec<Vec<String>> = text
            .split_whitespace()
            .map(|w| {
                let mut chars: Vec<String> = w.chars().map(|c| c.to_string()).collect();
                chars.push("</w>".into());
                chars
            })
            .collect();
        for word in &words {
            for symbol in word {
                if !tokens.contains(symbol) {
                    tokens.push(symbol.clone());
                }
            }
        }
        let mut merges = Vec::new();
        while tokens.len() < vocab_size {
            // Count adjacent pairs
            let mut counts: std::collections::HashMap<(String, String), usize> = std::collections::HashMap::new();
            for word in &words {
                for pair in word.windows(2) {
                    *counts.entry((pair[0].clone(), pair[1].clone())).or_insert(0) += 1;
                }
            }
            let best = counts.into_iter().max_by(|a, b| {
                a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0))
            });
            let Some(((a, b), count)) = best else { break };
            if count < 2 {
                break;
            }
            let merged = format!("{a}{b}");
            merges.push((a.clone(), b.clone()));
            if !tokens.contains(&merged) {
                tokens.push(merged.clone());
            }
            for word in words.iter_mut() {
                let mut next = Vec::new();
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                        next.push(merged.clone());
                        i += 2;
                    } else {
                        next.push(word[i].clone());
                        i += 1;
                    }
                }
                *word = next;
            }
        }
        BpeTokenizer { tokens, merges }
    }

    fn id_of(&self, token: &str) -> usize {
        self.tokens.iter().position(|t| t == token).unwrap_or(2) // UNK
    }

    /// Encode text to token IDs, wrapped in BOS/EOS. Unknown characters -> UNK.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = vec![self.id_of(BOS)];
        for word in text.split_whitespace() {
            let mut symbols: Vec<String> = word
                .chars()
                .map(|c| {
                    let s = c.to_string();
                    if self.tokens.contains(&s) { s } else { UNK.into() }
                })
                .collect();
            symbols.push("</w>".into());
            // Apply merges in learned order
            for (a, b) in &self.merges {
                let mut next = Vec::new();
                let mut i = 0;
                while i < symbols.len() {
                    if i + 1 < symbols.len() && &symbols[i] == a && &symbols[i + 1] == b {
                        next.push(format!("{a}{b}"));
                        i += 2;
                    } else {
                        next.push(symbols[i].clone());
                        i += 1;
                    }
                }
                symbols = next;
            }
            for symbol in symbols {
                ids.push(self.id_of(&symbol));
            }
        }
        ids.push(self.id_of(EOS));
        ids
    }

    /// Decode token IDs back to text. Special tokens are skipped,
    /// UNK becomes the replacement character.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        for id in ids {
            match self.tokens.get(*id).map(|t| t.as_str()) {
                Some(BOS) | Some(EOS) | None => {}
                Some(UNK) => out.push('\u{FFFD}'),
                Some(token) => out.push_str(&token.replace("</w>", " ")),
            }
        }
        out.trim().to_string()
    }

    pub fn save(&self, path: &str) -> Result<usize, String> {
        let mut out = String::from("PORTEX-BPE v1\n");
        for token in &self.tokens {
            out.push_str(&format!("token {}\n", token.bytes().map(|b| format!("{b:02x}")).collect::<String>()));
        }
        for (a, b) in &self.merges {
            out.push_str(&format!(
                "merge {} {}\n",
                a.bytes().map(|x| format!("{x:02x}")).collect::<String>(),
                b.bytes().map(|x| format!("{x:02x}")).collect::<String>()
            ));
        }
        std::fs::write(path, &out).map_err(|e| format!("cannot save tokenizer {path}: {e}"))?;
        Ok(out.len())
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot load tokenizer {path}: {e}"))?;
        let mut lines = content.lines();
        if lines.next() != Some("PORTEX-BPE v1") {
            return Err("not a Portex BPE tokenizer file".into());
        }
        let unhex = |hex: &str| -> String {
            let bytes: Vec<u8> = (0..hex.len() / 2)
                .filter_map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok())
                .collect();
            String::from_utf8(bytes).unwrap_or_default()
        };
        let mut tokens = Vec::new();
        let mut merges = Vec::new();
        for line in lines {
            if let Some(rest) = line.strip_prefix("token ") {
                tokens.push(unhex(rest.trim()));
            } else if let Some(rest) = line.strip_prefix("merge ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() == 2 {
                    merges.push((unhex(parts[0]), unhex(parts[1])));
                }
            }
        }
        if tokens.is_empty() {
            return Err("tokenizer file has no tokens".into());
        }
        Ok(BpeTokenizer { tokens, merges })
    }
}

thread_local! {
    static TOKENIZERS: std::cell::RefCell<std::collections::HashMap<usize, BpeTokenizer>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
    static NEXT_TOKENIZER_ID: std::cell::RefCell<usize> = std::cell::RefCell::new(1);
}

fn register_tokenizer(tokenizer: BpeTokenizer) -> usize {
    let id = NEXT_TOKENIZER_ID.with(|next| {
        let id = *next.borrow();
        *next.borrow_mut() += 1;
        id
    });
    TOKENIZERS.with(|t| t.borrow_mut().insert(id, tokenizer));
    id
}

pub fn train_tokenizer(text: &str, vocab_size: usize) -> (usize, usize) {
    let tokenizer = BpeTokenizer::train(text, vocab_size);
    let size = tokenizer.tokens.len();
    (register_tokenizer(tokenizer), size)
}

pub fn tokenizer_encode(id: usize, text: &str) -> Result<Vec<usize>, String> {
    TOKENIZERS.with(|t| {
        let t = t.borrow();
        let tokenizer = t.get(&id).ok_or(format!("tokenizer {id} not found"))?;
        Ok(tokenizer.encode(text))
    })
}

pub fn tokenizer_decode(id: usize, ids: &[usize]) -> Result<String, String> {
    TOKENIZERS.with(|t| {
        let t = t.borrow();
        let tokenizer = t.get(&id).ok_or(format!("tokenizer {id} not found"))?;
        Ok(tokenizer.decode(ids))
    })
}

pub fn tokenizer_tokens(id: usize) -> Result<Vec<String>, String> {
    TOKENIZERS.with(|t| {
        let t = t.borrow();
        let tokenizer = t.get(&id).ok_or(format!("tokenizer {id} not found"))?;
        Ok(tokenizer.tokens.clone())
    })
}

pub fn save_tokenizer(id: usize, path: &str) -> Result<usize, String> {
    TOKENIZERS.with(|t| {
        let t = t.borrow();
        let tokenizer = t.get(&id).ok_or(format!("tokenizer {id} not found"))?;
        tokenizer.save(path)
    })
}

pub fn load_tokenizer(path: &str) -> Result<usize, String> {
    Ok(register_tokenizer(BpeTokenizer::load(path)?))
}

/// Train a transformer with the BPE tokenizer connected to the training
/// engine: vocabulary = BPE tokens, training data = token IDs with BOS/EOS.
pub fn train_engine_bpe(
    text: &str,
    tokenizer_id: usize,
    steps: usize,
    batch: usize,
    accum: usize,
    lr: f64,
    weight_decay: f64,
    cfg: TransformerConfig,
) -> Result<(usize, usize, f64), String> {
    let tokenizer = TOKENIZERS.with(|t| {
        t.borrow().get(&tokenizer_id).cloned().ok_or(format!("tokenizer {tokenizer_id} not found"))
    })?;
    let ids = tokenizer.encode(text);
    let mut model = Transformer::with_vocab(tokenizer.tokens.clone(), cfg);
    model.train_engine_ids(&ids, steps, batch, accum, lr, weight_decay);
    let params = model.param_count();
    let loss = model.loss;
    Ok((register_model(model), params, loss))
}

/// Generate text from a BPE model using token IDs, decoded by the tokenizer.
pub fn generate_bpe(model_id: usize, tokenizer_id: usize, prompt: &str, count: usize, temperature: f64) -> Result<String, String> {
    let tokenizer = TOKENIZERS.with(|t| {
        t.borrow().get(&tokenizer_id).cloned().ok_or(format!("tokenizer {tokenizer_id} not found"))
    })?;
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&model_id).ok_or(format!("model {model_id} not found"))?;
        let mut prompt_ids = tokenizer.encode(prompt);
        prompt_ids.retain(|id| tokenizer.tokens.get(*id).map(|t| t.as_str()) != Some(EOS));
        let ids = model.generate_ids(&prompt_ids, count, temperature);
        Ok(tokenizer.decode(&ids))
    })
}
