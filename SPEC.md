# Portex Language Specification (v0.15.0)

Portex is Python-like to write and compiles through Rust to native code.
This specification defines current behavior; anything not listed here is
not guaranteed. Interpreter and compiler must produce equivalent results
for every program in `examples/` and `tests/` (parity-tested in CI).

## Values
- Numbers (IEEE-754 double; integers print without a decimal point)
- Strings (single or double quotes, f-strings), booleans `True`/`False`
  (also `true`/`false`), `None` (also `nil`) — one consistent null value
- Lists `[1, 2]`, tuples `(1, 2)`, dicts `{"a": 1}`, sets `{1, 2}`
- Functions (first-class, closures, `lambda`), classes with inheritance

## Operators (precedence, high to low)
1. indexing, slicing, attribute, call
2. unary `-`, `not` / `!`
3. `*`, `/`, `%`
4. `+`, `-` (string/list concatenation with `+`)
5. comparisons `< <= > >=`, `in`, `not in`, `is`
6. equality `==`, `!=`
7. `and` / `&&`
8. `or` / `||`
9. ternary `a if cond else b`
Binary operators are left-associative. Division by zero is a runtime
error (catchable with try/except). `and`/`or` short-circuit.

## Statements
Assignment and augmented assignment (`+=` etc.), `if/elif/else`,
`while`, `for x in iterable`, `break`, `continue`, `pass`, `def` with
`return`, `class` with `__init__` and methods, inheritance by
`class Child(Parent)`, `try/except/finally`, `raise`, `assert`,
`with open(...) as f`, `yield` (generators collect to a list),
decorators (interpreter), imports: `import math`,
`import itertools as it`, `from math import sqrt`.
Brace syntax (`let`, `fn`, `{ }`) is also accepted.

## Scoping
Lexical scopes. Functions capture their defining environment (closures).
Assignment creates/updates a variable in the current scope chain.
Recursion is supported.

## Errors
Syntax and runtime errors print `Portex error: <message>` and exit 1.
Unknown variables, wrong argument counts, and division by zero are
runtime errors, never silent wrong answers. Line/column diagnostics are
on the roadmap (Stage 1); today messages name the problem.

## Standard library
math, random, time, json, os, sys, string, datetime, collections,
itertools, re (literal substring operations, not a full regex engine),
base64, csv, statistics, requests (via curl), pathlib, hashlib
(FNV-1a fingerprint, NOT cryptographic), ai (see README AI sections).
Honest stubs are documented in README; do not rely on them as complete.

## AI library
Tensor engine (1D/2D/3D, broadcasting, batch matmul), tensor autograd,
matrix gradients, transformer (multi-head attention, positional
embeddings, pre-layer-norm, SwiGLU), BPE tokenizer with BOS/EOS/UNK,
training engine (batching, gradient accumulation, AdamW, loss tracking),
checkpoints, INT8 quantization, pretrained weight export/load, top-k
inference. CPU only; no GPU backend yet. Educational scale, not
ChatGPT-scale.
