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
    fn weight(&mut self, scale: f64) -> Var {
        var((self.next() * 2.0 - 1.0) * scale)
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
        // Bigger than the original 16-dimensional embeddings:
        // 32-dim embeddings, 4 attention heads, 2 transformer layers.
        TransformerConfig { emb_dim: 32, heads: 4, layers: 2, context: 16 }
    }
}

struct Layer {
    wq: Vec<Vec<Var>>,
    wk: Vec<Vec<Var>>,
    wv: Vec<Vec<Var>>,
    wo: Vec<Vec<Var>>,
    w1: Vec<Vec<Var>>,
    b1: Vec<Var>,
    w2: Vec<Vec<Var>>,
    b2: Vec<Var>,
    ln1_g: Vec<Var>,
    ln1_b: Vec<Var>,
    ln2_g: Vec<Var>,
    ln2_b: Vec<Var>,
}

struct Transformer {
    vocab: Vec<char>,
    cfg: TransformerConfig,
    tok_emb: Vec<Vec<Var>>,
    pos_emb: Vec<Vec<Var>>,
    layers: Vec<Layer>,
    head: Vec<Vec<Var>>,
    loss: f64,
}

fn proj(xs: &[Vec<Var>], w: &[Vec<Var>]) -> Vec<Vec<Var>> {
    xs.iter()
        .map(|x| {
            (0..w[0].len())
                .map(|j| vsum((0..x.len()).map(|i| vmul(&x[i], &w[i][j])).collect()))
                .collect()
        })
        .collect()
}

fn layer_norm(xs: &[Vec<Var>], gain: &[Var], bias: &[Var]) -> Vec<Vec<Var>> {
    xs.iter()
        .map(|x| {
            let n = x.len() as f64;
            let mean = vscale(&vsum(x.to_vec()), 1.0 / n);
            let variance = vscale(
                &vsum(x.iter().map(|v| { let d = vadd(v, &vscale(&mean, -1.0)); vmul(&d, &d) }).collect()),
                1.0 / n,
            );
            // inv_std = (variance + eps)^-0.5 via exp(-0.5 * log(variance + eps))
            let inv_std = vexp(&vscale(&vlog(&vadd(&variance, &var(1e-5))), -0.5));
            x.iter()
                .enumerate()
                .map(|(j, v)| {
                    let normed = vmul(&vadd(v, &vscale(&mean, -1.0)), &inv_std);
                    vadd(&vmul(&normed, &gain[j]), &bias[j])
                })
                .collect()
        })
        .collect()
}

impl Transformer {
    fn new(text: &str, cfg: TransformerConfig) -> Self {
        // Large character vocabulary, plus any extra characters in the text.
        let mut vocab = large_char_vocab();
        for c in text.chars() {
            if !vocab.contains(&c) {
                vocab.push(c);
            }
        }
        let v = vocab.len();
        let emb = cfg.emb_dim;
        let hid = emb * 2;
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let mat = |rng: &mut Rng, rows: usize, cols: usize, s: f64| -> Vec<Vec<Var>> {
            (0..rows).map(|_| (0..cols).map(|_| rng.weight(s)).collect()).collect()
        };
        let mut layers = Vec::new();
        for _ in 0..cfg.layers {
            layers.push(Layer {
                wq: mat(&mut rng, emb, emb, 0.15),
                wk: mat(&mut rng, emb, emb, 0.15),
                wv: mat(&mut rng, emb, emb, 0.15),
                wo: mat(&mut rng, emb, emb, 0.15),
                w1: mat(&mut rng, emb, hid, 0.15),
                b1: (0..hid).map(|_| var(0.0)).collect(),
                w2: mat(&mut rng, hid, emb, 0.15),
                b2: (0..emb).map(|_| var(0.0)).collect(),
                ln1_g: (0..emb).map(|_| var(1.0)).collect(),
                ln1_b: (0..emb).map(|_| var(0.0)).collect(),
                ln2_g: (0..emb).map(|_| var(1.0)).collect(),
                ln2_b: (0..emb).map(|_| var(0.0)).collect(),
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
        }
    }

    fn params(&self) -> Vec<Var> {
        let mut out = Vec::new();
        for m in [&self.tok_emb, &self.pos_emb, &self.head] {
            for row in m {
                out.extend(row.iter().cloned());
            }
        }
        for layer in &self.layers {
            for m in [&layer.wq, &layer.wk, &layer.wv, &layer.wo, &layer.w1, &layer.w2] {
                for row in m {
                    out.extend(row.iter().cloned());
                }
            }
            for v in [&layer.b1, &layer.b2, &layer.ln1_g, &layer.ln1_b, &layer.ln2_g, &layer.ln2_b] {
                out.extend(v.iter().cloned());
            }
        }
        out
    }

    fn forward(&self, ids: &[usize]) -> Vec<Var> {
        let emb = self.cfg.emb_dim;
        let heads = self.cfg.heads.max(1);
        let head_dim = (emb / heads).max(1);
        let mut xs: Vec<Vec<Var>> = ids
            .iter()
            .enumerate()
            .map(|(pos, id)| {
                (0..emb).map(|j| vadd(&self.tok_emb[*id][j], &self.pos_emb[pos][j])).collect()
            })
            .collect();
        for layer in &self.layers {
            // Multi-head causal self-attention with pre-layer-norm
            let normed = layer_norm(&xs, &layer.ln1_g, &layer.ln1_b);
            let q = proj(&normed, &layer.wq);
            let k = proj(&normed, &layer.wk);
            let v = proj(&normed, &layer.wv);
            let scale = 1.0 / (head_dim as f64).sqrt();
            let mut attn_out: Vec<Vec<Var>> = Vec::new();
            for t in 0..ids.len() {
                let mut mixed = vec![var(0.0); emb];
                for h in 0..heads {
                    let offset = h * head_dim;
                    let scores: Vec<Var> = (0..=t)
                        .map(|s| {
                            vscale(&vsum((0..head_dim).map(|j| vmul(&q[t][offset + j], &k[s][offset + j])).collect()), scale)
                        })
                        .collect();
                    let max = scores.iter().map(|s| s.borrow().data).fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<Var> = scores.iter().map(|s| vexp(&vadd(s, &var(-max)))).collect();
                    let denom = vsum(exps.clone());
                    let inv = vexp(&vscale(&vlog(&denom), -1.0));
                    let weights: Vec<Var> = exps.iter().map(|e| vmul(e, &inv)).collect();
                    for j in 0..head_dim {
                        mixed[offset + j] = vsum((0..=t).map(|s| vmul(&weights[s], &v[s][offset + j])).collect());
                    }
                }
                attn_out.push(mixed);
            }
            let projected = proj(&attn_out, &layer.wo);
            for t in 0..ids.len() {
                for j in 0..emb {
                    xs[t][j] = vadd(&xs[t][j], &projected[t][j]);
                }
            }
            // Feed-forward MLP with pre-layer-norm and residual
            let normed = layer_norm(&xs, &layer.ln2_g, &layer.ln2_b);
            let hidden = proj(&normed, &layer.w1);
            let hidden: Vec<Vec<Var>> = hidden
                .iter()
                .map(|row| row.iter().enumerate().map(|(j, h)| vrelu(&vadd(h, &layer.b1[j]))).collect())
                .collect();
            let ff = proj(&hidden, &layer.w2);
            for t in 0..ids.len() {
                for j in 0..emb {
                    xs[t][j] = vadd(&xs[t][j], &vadd(&ff[t][j], &layer.b2[j]));
                }
            }
        }
        let last = &xs[ids.len() - 1];
        (0..self.vocab.len())
            .map(|j| vsum((0..emb).map(|i| vmul(&last[i], &self.head[i][j])).collect()))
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
            let end = (start + self.cfg.context).min(ids.len() - 1);
            let context = &ids[start..end];
            let target = ids[end];
            let logits = self.forward(context);
            let max = logits.iter().map(|l| l.borrow().data).fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<Var> = logits.iter().map(|l| vexp(&vadd(l, &var(-max)))).collect();
            let denom = vsum(exps.clone());
            let logp = vadd(&vlog(&exps[target]), &vscale(&vlog(&denom), -1.0));
            let loss = vscale(&logp, -1.0);
            self.loss = loss.borrow().data;
            for p in &params {
                p.borrow_mut().grad = 0.0;
            }
            backward(&loss);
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
            let start = ids.len().saturating_sub(self.cfg.context);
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
    train_transformer_config(text, steps, TransformerConfig::default())
}

/// Train with a custom architecture: embedding dimension, attention heads,
/// transformer layers, and context length. Bigger = smarter but slower.
pub fn train_transformer_config(text: &str, steps: usize, cfg: TransformerConfig) -> (usize, usize, f64) {
    let mut model = Transformer::new(text, cfg);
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

/// Returns [parameters, loss, vocab_size, emb_dim, heads, layers, context].
pub fn model_info(id: usize) -> Result<(usize, f64, usize, usize, usize, usize, usize), String> {
    MODELS.with(|models| {
        let models = models.borrow();
        let model = models.get(&id).ok_or(format!("model {id} not found"))?;
        Ok((model.params().len(), model.loss, model.vocab.len(), model.cfg.emb_dim, model.cfg.heads, model.cfg.layers, model.cfg.context))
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
        let codes: Vec<String> = model.vocab.iter().map(|c| (*c as u32).to_string()).collect();
        out.push_str(&format!("vocab {}\n", codes.join(" ")));
        let weights: Vec<String> = model
            .params()
            .iter()
            .map(|p| format!("{:.10}", p.borrow().data))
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
    let mut vocab: Vec<char> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    for line in lines {
        if let Some(rest) = line.strip_prefix("config ") {
            let nums: Vec<usize> = rest.split_whitespace().filter_map(|n| n.parse().ok()).collect();
            if nums.len() == 4 {
                cfg = TransformerConfig { emb_dim: nums[0], heads: nums[1], layers: nums[2], context: nums[3] };
            }
        } else if let Some(rest) = line.strip_prefix("loss ") {
            loss = rest.trim().parse().unwrap_or(0.0);
        } else if let Some(rest) = line.strip_prefix("vocab ") {
            vocab = rest
                .split_whitespace()
                .filter_map(|n| n.parse::<u32>().ok())
                .filter_map(char::from_u32)
                .collect();
        } else if let Some(rest) = line.strip_prefix("weights ") {
            weights = rest.split_whitespace().filter_map(|n| n.parse().ok()).collect();
        }
    }
    if vocab.is_empty() || weights.is_empty() {
        return Err("checkpoint is missing vocabulary or weights".into());
    }
    let seed_text: String = vocab.iter().collect();
    let mut model = Transformer::new(&seed_text, cfg);
    model.vocab = vocab;
    // Rebuild embedding/head rows if vocabulary size differs from seed build.
    let params = model.params();
    if params.len() != weights.len() {
        return Err(format!(
            "checkpoint weight count {} does not match architecture {}",
            weights.len(),
            params.len()
        ));
    }
    for (param, value) in params.iter().zip(weights.iter()) {
        param.borrow_mut().data = *value;
    }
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
                    let weights: Vec<f64> =
                        model.params().iter().map(|p| p.borrow().data).collect();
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
    let params = model.params();
    let avg_loss = if results.is_empty() {
        0.0
    } else {
        results.iter().map(|(_, l)| l).sum::<f64>() / results.len() as f64
    };
    for (i, param) in params.iter().enumerate() {
        let values: Vec<f64> = results
            .iter()
            .filter_map(|(weights, _)| weights.get(i).copied())
            .collect();
        if !values.is_empty() {
            param.borrow_mut().data = values.iter().sum::<f64>() / values.len() as f64;
        }
    }
    model.loss = avg_loss;
    let count = params.len();
    (register_model(model), count, avg_loss)
}
