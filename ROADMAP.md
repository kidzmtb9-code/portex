# Portex Roadmap to v1.0.0

Delivered in tested stages. A feature is done only when tests pass in
interpreter AND compiled mode.

## Stage 1 — Foundation (in progress, v0.15.0)
- [x] Language specification (SPEC.md)
- [x] CLI: --version, --help, run, build, check, lint, fmt, repl, new, test
- [x] Test suite in tests/ + `portex test`
- [x] CI (GitHub Actions): build, tests, example parity
- [x] `and`/`or`/`not` keywords
- [ ] Split main.rs into lexer/parser/runtime/builtins modules
- [ ] Line/column diagnostics, stack traces
- [ ] Default arguments, *args/**kwargs, super()
- [ ] Execution limits, fuzz tests for lexer/parser

## Stage 2 — Compiler
- [ ] rustc error mapping to .px lines, constant folding, dead-code
      elimination, build cache, debug/release modes, cross-platform builds

## Stage 3 — Developer experience
- [ ] LSP: references, rename, formatting, signature help, code actions
- [ ] VS Code Marketplace, debugger

## Stage 4 — Standard library
- [ ] logging, subprocess, threading, socket, http, sqlite3, unittest,
      argparse; real regex; real SHA-256/MD5

## Stage 5 — Ecosystem
- [ ] portex-pm package manager, registry, lockfiles, publish

## Stage 6 — AI framework
- [ ] SGD, conv/recurrent layers, ONNX/GGUF investigation, GPU design

## Stage 7 — Security and testing
- [ ] Resource limits, dependency auditing, cross-platform CI matrix

## Stage 8 — Release
- [ ] Installers/binaries for Windows, Linux, macOS, checksums,
      GitHub Releases, docs website, v1.0.0
