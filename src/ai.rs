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
    fn weight(&mut self, scale: f64) -> Var {
        var((self.next() * 2.0 - 1.0) * scale)
    }
}

const CTX: usize = 12;
const EMB: usize = 16;
const HID: usize = 32;

struct Transformer {
    vocab: Vec<char>,
    tok_emb: Vec<Vec<Var>>,
    pos_emb: Vec<Vec<Var>>,
    wq: Vec<Vec<Var>>,
    wk: Vec<Vec<Var>>,
    wv: Vec<Vec<Var>>,
    wo: Vec<Vec<Var>>,
    w1: Vec<Vec<Var>>,
    b1: Vec<Var>,
    w2: Vec<Vec<Var>>,
    b2: Vec<Var>,
    head: Vec<Vec<Var>>,
    loss: f64,
}

impl Transformer {
    fn new(text: &str) -> Self {
        let vocab = char_vocab(text);
        let v = vocab.len();
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let mat = |rng: &mut Rng, rows: usize, cols: usize, s: f64| -> Vec<Vec<Var>> {
            (0..rows).map(|_| (0..cols).map(|_| rng.weight(s)).collect()).collect()
        };
        Transformer {
            tok_emb: mat(&mut rng, v, EMB, 0.3),
            pos_emb: mat(&mut rng, CTX, EMB, 0.1),
            wq: mat(&mut rng, EMB, EMB, 0.2),
            wk: mat(&mut rng, EMB, EMB, 0.2),
            wv: mat(&mut rng, EMB, EMB, 0.2),
            wo: mat(&mut rng, EMB, EMB, 0.2),
            w1: mat(&mut rng, EMB, HID, 0.2),
            b1: (0..HID).map(|_| var(0.0)).collect(),
            w2: mat(&mut rng, HID, EMB, 0.2),
            b2: (0..EMB).map(|_| var(0.0)).collect(),
            head: mat(&mut rng, EMB, v, 0.2),
            vocab,
            loss: 0.0,
        }
    }

    fn params(&self) -> Vec<Var> {
        let mut out = Vec::new();
        for m in [&self.tok_emb, &self.pos_emb, &self.wq, &self.wk, &self.wv, &self.wo, &self.w1, &self.w2, &self.head] {
            for row in m {
                out.extend(row.iter().cloned());
            }
        }
        out.extend(self.b1.iter().cloned());
        out.extend(self.b2.iter().cloned());
        out
    }

    fn forward(&self, ids: &[usize]) -> Vec<Var> {
        // Embeddings + positions
        let mut xs: Vec<Vec<Var>> = ids
            .iter()
            .enumerate()
            .map(|(pos, id)| {
                (0..EMB).map(|j| vadd(&self.tok_emb[*id][j], &self.pos_emb[pos][j])).collect()
            })
            .collect();
        let proj = |xs: &[Vec<Var>], w: &[Vec<Var>]| -> Vec<Vec<Var>> {
            xs.iter()
                .map(|x| {
                    (0..w[0].len())
                        .map(|j| {
                            let mut acc = var(0.0);
                            for i in 0..x.len() {
                                acc = vadd(&acc, &vmul(&x[i], &w[i][j]));
                            }
                            acc
                        })
                        .collect()
                })
                .collect()
        };
        // Single-head causal self-attention
        let q = proj(&xs, &self.wq);
        let k = proj(&xs, &self.wk);
        let v = proj(&xs, &self.wv);
        let scale = 1.0 / (EMB as f64).sqrt();
        let mut attn_out: Vec<Vec<Var>> = Vec::new();
        for t in 0..ids.len() {
            let scores: Vec<Var> = (0..=t)
                .map(|s| {
                    let mut acc = var(0.0);
                    for j in 0..EMB {
                        acc = vadd(&acc, &vmul(&q[t][j], &k[s][j]));
                    }
                    vscale(&acc, scale)
                })
                .collect();
            let max = scores.iter().map(|s| s.borrow().data).fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<Var> = scores.iter().map(|s| vexp(&vadd(s, &var(-max)))).collect();
            let mut denom = var(0.0);
            for e in &exps {
                denom = vadd(&denom, e);
            }
            let inv = vexp(&vscale(&vlog(&denom), -1.0));
            let weights: Vec<Var> = exps.iter().map(|e| vmul(e, &inv)).collect();
            let mixed: Vec<Var> = (0..EMB)
                .map(|j| {
                    let mut acc = var(0.0);
                    for s in 0..=t {
                        acc = vadd(&acc, &vmul(&weights[s], &v[s][j]));
                    }
                    acc
                })
                .collect();
            attn_out.push(mixed);
        }
        let projected = proj(&attn_out, &self.wo);
        for t in 0..ids.len() {
            for j in 0..EMB {
                xs[t][j] = vadd(&xs[t][j], &projected[t][j]);
            }
        }
        // Feed-forward MLP with residual
        let hidden = proj(&xs, &self.w1);
        let hidden: Vec<Vec<Var>> = hidden
            .iter()
            .map(|row| row.iter().enumerate().map(|(j, h)| vrelu(&vadd(h, &self.b1[j]))).collect())
            .collect();
        let ff = proj(&hidden, &self.w2);
        for t in 0..ids.len() {
            for j in 0..EMB {
                xs[t][j] = vadd(&xs[t][j], &vadd(&ff[t][j], &self.b2[j]));
            }
        }
        // Output head on last position
        let last = &xs[ids.len() - 1];
        (0..self.vocab.len())
            .map(|j| {
                let mut acc = var(0.0);
                for i in 0..EMB {
                    acc = vadd(&acc, &vmul(&last[i], &self.head[i][j]));
                }
                acc
            })
            .collect()
    }

    fn train(&mut self, text: &str, steps: usize, lr: f64) {
        let ids: Vec<usize> = text
            .chars()
            .filter_map(|c| self.vocab.iter().position(|v| *v == c))
            .collect();
        if ids.len() < 2 {
            return;
        }
        let params = self.params();
        let mut m = vec![0.0; params.len()];
        let mut vv = vec![0.0; params.len()];
        let mut rng = Rng(12345);
        for step in 1..=steps {
            let start = (rng.next() * (ids.len() - 1) as f64) as usize;
            let end = (start + CTX).min(ids.len() - 1);
            let context = &ids[start..end];
            let target = ids[end];
            let logits = self.forward(context);
            let max = logits.iter().map(|l| l.borrow().data).fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<Var> = logits.iter().map(|l| vexp(&vadd(l, &var(-max)))).collect();
            let mut denom = var(0.0);
            for e in &exps {
                denom = vadd(&denom, e);
            }
            // Cross-entropy loss: -log p(target)
            let logp = vadd(&vlog(&exps[target]), &vscale(&vlog(&denom), -1.0));
            let loss = vscale(&logp, -1.0);
            self.loss = loss.borrow().data;
            for p in &params {
                p.borrow_mut().grad = 0.0;
            }
            backward(&loss);
            // Adam optimizer
            let (b1, b2, eps) = (0.9, 0.999, 1e-8);
            for (i, p) in params.iter().enumerate() {
                let g = p.borrow().grad.clamp(-5.0, 5.0);
                m[i] = b1 * m[i] + (1.0 - b1) * g;
                vv[i] = b2 * vv[i] + (1.0 - b2) * g * g;
                let m_hat = m[i] / (1.0 - b1.powi(step as i32));
                let v_hat = vv[i] / (1.0 - b2.powi(step as i32));
                p.borrow_mut().data -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        }
    }

    fn generate(&self, prompt: &str, count: usize, temperature: f64) -> String {
        let mut ids: Vec<usize> = prompt
            .chars()
            .filter_map(|c| self.vocab.iter().position(|v| *v == c))
            .collect();
        if ids.is_empty() {
            ids.push(0);
        }
        let mut rng = Rng(987654321);
        let temp = if temperature <= 0.0 { 0.8 } else { temperature };
        for _ in 0..count {
            let start = ids.len().saturating_sub(CTX);
            let logits = self.forward(&ids[start..]);
            let values: Vec<f64> = logits.iter().map(|l| l.borrow().data / temp).collect();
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
        ids.iter().filter_map(|i| self.vocab.get(*i)).collect()
    }
}

// Model registry so Portex code can hold a model by id number.
thread_local! {
    static MODELS: RefCell<HashMap<usize, Transformer>> = RefCell::new(HashMap::new());
    static NEXT_ID: RefCell<usize> = const { RefCell::new(1) };
}

/// Train a transformer language model on text. Returns [model_id, params, final_loss].
pub fn train_transformer(text: &str, steps: usize) -> (usize, usize, f64) {
    let mut model = Transformer::new(text);
    model.train(text, steps, 0.01);
    let params = model.params().len();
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

/// Returns [parameter_count, final_training_loss, vocabulary_size].
pub fn model_info(id: usize) -> Result<(usize, f64, usize), String> {
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&id).ok_or(format!("model {id} not found"))?;
        Ok((model.params().len(), model.loss, model.vocab.len()))
    })
}
