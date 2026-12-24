# Portex Programming Language

Portex is a programming language created by **Pragyan Basnet** (current
version **v0.15.0**; see CHANGELOG.md). Written in Rust. Portex is
Python-like to write and has an interpreter AND a compiler: the compiler
turns Portex code into Rust code, then rustc turns that into a native
executable. It includes a standard library, an LSP server for all major
editors, and a built-in AI library (tensors, autograd, transformer, BPE
tokenizer, training engine). Language behavior is defined in SPEC.md;
the path to v1.0.0 is in ROADMAP.md.

## Run or compile a Portex program
```bash
cargo run --release -- run examples/hello.px          # interpreter
cargo run --release -- build examples/hello.px        # compile to native executable ./hello
cargo run --release -- emit-rust examples/hello.px    # see generated Rust code
portex --version   # version
portex --help      # all commands: run build check lint fmt repl new test
portex test        # run the test suite in tests/
portex new my-project
```

## Language guide

Variables:
```portex
let name = "Pragyan"
let score = 10
score = score + 1
print(name, score)
```

Conditions:
```portex
if score >= 10 {
    print("great")
} else {
    print("keep practicing")
}
```

Loops:
```portex
let i = 1
while i <= 5 {
    print(i)
    i = i + 1
}
```

Functions:
```portex
fn add(a, b) {
    return a + b
}
print(add(3, 4))
```

Built-in functions: `print(...)`, `len("text")`, `str(value)`, `num("42")`.
Comments start with `//` or `#`. File extension: `.px`.

## Examples
- `examples/hello.px`
- `examples/fibonacci.px` (recursion)
- `examples/fizzbuzz.px`

Arrays and for loops (Python-like):
```portex
let skills = ["HTML", "CSS", "Rust"]
push(skills, "Portex")
for skill in skills {
    print("I know", skill)
}
for n in range(1, 11) {
    print(n)
}
```

## Speed
Portex is Python-like to write, but it compiles to native code through Rust.
Fibonacci(25) test on this machine: Portex compiled about 0.010s,
Python about 0.051s (roughly 5x faster on this test).

## Ideas for v0.4
User input, string methods, dictionaries, and a REPL.

## Python-style Portex (v0.7.0)
Portex accepts Python-style syntax: `def`, indentation blocks, `elif`,
`True`/`False`/`None`, lists, dictionaries, methods like `append()` and
`upper()`, and built-ins `input`, `type`, `int`, `float`, `abs`, `sum`,
`min`, `max`, `len`, `range`, `print`. See `examples/python_style.px`.
Unlike Python, Portex compiles to native code through Rust for speed.
Not yet: classes, imports/modules, exceptions, generators, decorators,
and Python's huge standard library. Those are roadmap items, added step by step.

## Portex v0.7.0: classes and more Python features
Classes with `__init__` and methods, `import math` / `import random` /
`import time`, `try` / `except`, f-strings, and list comprehensions.
See `examples/classes.px`. Still roadmap: inheritance, decorators,
generators, file handling, and a bigger standard library.

## Portex v0.7.0: even more Python features
Inheritance, lambda, map/filter, sorted/reversed/enumerate/zip, slicing,
`in` / `not in` / `is`, ternary expressions, break/continue/pass,
augmented assignment (`+=`), generators with `yield`, file handling with
`open` and `with`, `assert`, `raise`, decorators (interpreter),
`import json` / `import os` / `import sys`, string `join` / `format`,
tuples and set literals. See `examples/everything.px`.
Python's full standard library (thousands of modules built over 30 years)
cannot be copied in one step; Portex grows it module by module while
compiling to native code for speed.

## Portex v0.7.0: standard library + LSP server
Libraries: math (full trig/log/factorial/gcd/lcm), random, time, json
(dumps/loads), os + os.path, sys, string, datetime, collections.Counter,
itertools, re, base64, csv, statistics, requests.get, pathlib, hashlib.
`from math import sqrt` and `import itertools as it` work. More builtins
(chr/ord/hex/bin/round/pow/any/all/set/tuple...) and string/list/dict
methods. Single-quoted strings work too. See `examples/libraries.px`.

LSP server: `portex-lsp` (Rust, `src/bin/portex-lsp.rs`) speaks the
Language Server Protocol over stdio: diagnostics, completion (keywords,
builtins, modules, your own functions/classes), hover docs,
go-to-definition, and document symbols. The VS Code extension in
`vscode-portex/` connects to it (set `portex.serverPath` if needed;
run `npm install` in the extension folder for vscode-languageclient).

Editor support for all IDEs lives in `editors/` (VS Code, Neovim, Emacs, Sublime Text, Helix, Zed, JetBrains, Kate) — one LSP server, every editor.

## AI library (v0.8.0)

`import ai` gives Portex a built-in AI library, in interpreter and compiled modes:

- Tensors and matrix multiplication: `ai.matmul`, `ai.transpose`, `ai.add`, `ai.scale`
- Neural network layers: `ai.linear` (dense), `ai.attention` (scaled dot-product), `ai.relu`, `ai.sigmoid`, `ai.tanh`, `ai.softmax`, `ai.mse`
- Automatic differentiation: scalar autograd engine powering training; `ai.autograd(x)` shows value and derivative
- Tokenizer: `ai.tokenize` (words), `ai.vocab`, `ai.encode`, `ai.decode` (characters)
- Transformer architecture: embeddings, causal self-attention, feed-forward MLP, residual connections, Adam optimizer, cross-entropy loss
- Training and inference: `ai.train_transformer(text, steps)` returns `[model_id, parameters, loss]`; `ai.generate(model_id, prompt, count, temperature)` generates text; `ai.model_info(model_id)` reports parameters, loss, vocabulary size

See `examples/ai.px`. This is a small educational model (thousands of parameters), not a ChatGPT-scale system: big LLMs need billions of parameters, huge datasets, and GPU clusters.

### Bigger models, dataset pipeline, checkpoints, distributed training (v0.10.0)

- Embeddings are now **32-dimensional by default** (was 16), with **4 attention heads**, **2 transformer layers**, layer normalization, and context 16. Architecture is configurable: `ai.train_transformer(text, steps, emb_dim, heads, layers, context)` — try 64 or 128 for bigger models (slower on CPU).
- **Large character vocabulary**: 225 characters (printable ASCII + whitespace + Devanagari for Nepali/Hindi), plus any extra characters in your text. `ai.large_vocab()` lists them.
- **Dataset pipeline**: `ai.load_dataset(path)`, `ai.clean_text(text)`, `ai.dataset_stats(text)`, `ai.split_dataset(text, ratio)`, `ai.batches(text, chunk_size)`.
- **Production checkpoints**: `ai.save_model(model_id, path)` saves architecture, vocabulary, loss, and all weights; `ai.load_model(path)` restores it in any later run.
- **Distributed training**: `ai.train_distributed(text, steps, workers, emb_dim, heads, layers, context)` splits the dataset across worker threads (data parallel), trains a replica per worker, and averages the weights into one model.

### Core tensor engine (v0.11.0)

- **Tensor autograd replaces scalar autograd for training**: whole-matrix automatic differentiation (matmul, transpose, add/bias, scale, relu, softmax, layer norm, embedding gather, head slicing/concatenation, cross-entropy) with exact backward formulas. The full AI example (800 training steps + checkpoint + distributed) now runs in about **2 seconds instead of 33**.
- **1D / 2D / 3D tensors** with flat contiguous storage: `ai.shape(t)`, `ai.broadcast_add(a, b)`, `ai.broadcast_mul(a, b)` (NumPy-style broadcasting, e.g. 2D + 1D, 3D + 2D), `ai.batch_matmul(a, b)` for batched 3D matrix multiplication.
- **Numerical stability**: softmax subtracts the row maximum (`ai.softmax_nd` handles values like 1000+ safely), layer norm uses epsilon, cross-entropy uses the log-sum-exp trick, gradients are clamped during training.
- **Gradient calculation for matrices**: `ai.gradient_matmul(a, b)`, `ai.gradient_relu(a)`, `ai.gradient_softmax(a, w)`, `ai.gradient_linear(x, w, b)`, `ai.clip_gradients(grad, max_norm)`, and `ai.gradient_check(a, b)` which verifies analytic gradients against finite differences (max diff ~2e-8 in the example).

### LLM training engine (v0.12.0)

- **Modern transformer**: multi-head causal self-attention, learned positional embeddings, pre-layer-normalization, and **SwiGLU feed-forward layers** (LLaMA-style `silu(gate) * up -> down`, no biases), all trained by backpropagation through the tensor autograd engine.
- **Longer context windows**: context is configurable per model; `ai.train_engine` defaults to a 64-token context (pass a larger value for longer).
- **Training engine** — `ai.train_engine(text, steps, batch_size, grad_accum_steps, lr, weight_decay, emb, heads, layers, context)`:
  - mini-batching and **gradient accumulation** (gradients accumulate over `batch_size * grad_accum_steps` micro-batches before each optimizer step, simulating a larger batch),
  - **AdamW optimizer** with decoupled weight decay,
  - dataset loading/tokenization via the dataset pipeline (`load_dataset`, `clean_text`, `batches`, character tokenizer with the 225-char large vocabulary),
  - **loss tracking**: `ai.loss_history(model)` returns the loss at every step; `ai.training_metrics(model)` returns `[first, last, best, average, steps]`.
- Model checkpoints (`save_model` / `load_model`) work with the new architecture.

### Pretrained weights, quantization, efficient inference, chat (v0.13.0)

- **Compatible pretrained model weights**: `ai.export_weights(model, path)` saves weights + config + vocabulary as JSON; `ai.load_pretrained(path)` loads them back with architecture validation.
- **Quantized models**: `ai.save_quantized(model, path)` stores INT8 weights (about 75 KB vs ~500 KB for the text checkpoint in the example); `ai.load_quantized(path)` restores and generates with tiny accuracy loss.
- **Efficient inference**: `ai.generate_topk(model, prompt, count, temperature, top_k)` — top-k sampling with repetition penalty for cleaner decoding.
- **GPU acceleration (explored)**: `ai.device_info()` reports the compute device. Portex runs on CPU today (multi-core, distributed worker threads); a CUDA/Metal GPU backend needs a GPU machine to build and verify, so it is not claimed yet.
- **Portex Chat**: `chat/index.html` is a ChatGPT-like interface with sidebar history, conversation memory, and typing indicator. It runs a small demo brain in the browser; connect a backend running your trained checkpoint for real model replies. Not deployed — deploy only on Pragyan's order.

### BPE tokenizer (v0.14.0)

- **Byte Pair Encoding**: `ai.train_tokenizer(text, vocab_size)` learns merge rules from your corpus (most frequent adjacent pair first, deterministic tie-breaking) and builds the vocabulary.
- **Special tokens**: `<BOS>` (beginning), `<EOS>` (end), `<UNK>` (unknown) are always ids 0, 1, 2. Encoding wraps text in BOS/EOS; unknown characters become UNK and decode as `�`.
- **Encode/decode**: `ai.tokenizer_encode(tok, text)` -> token IDs, `ai.tokenizer_decode(tok, ids)` -> text, `ai.tokenizer_tokens(tok)` lists the vocabulary. Round-trip tested: `"pragyan built portex"` -> `[0, 37, 50, 31, 1]` -> `"pragyan built portex"`.
- **Save/load**: `ai.save_tokenizer(tok, path)` / `ai.load_tokenizer(path)` persist vocabulary + merges.
- **Connected to the training engine**: `ai.train_engine_bpe(text, tok, steps, batch, grad_accum, lr, weight_decay)` trains the transformer on BPE token IDs (vocabulary = BPE tokens); `ai.generate_bpe(model, tok, prompt, count, temperature)` generates by token IDs, stops at EOS, and decodes through the tokenizer.
- **Checkpoint compatibility**: checkpoints now store token vocabularies (hex), and old character-code checkpoints still load. BPE model checkpoints save/load and generate identically.
