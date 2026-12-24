# Portex in every editor (LSP)

Portex uses the **Language Server Protocol (LSP)**, the universal standard
created so one language server works in every editor. The `portex-lsp`
program is editor-independent: build it once, then point any LSP-capable
editor at it.

```bash
cargo build --release   # makes target/release/portex and target/release/portex-lsp
```

Put `portex-lsp` somewhere on your PATH (or use its full path in the
configs below). Every editor then gets the same features: autocomplete,
hover help, error warnings, go-to-definition, and document symbols for
`.px` files.

## VS Code
Use the extension in `../vscode-portex/` (`npm install`, then F5), or set
`portex.serverPath` to your `portex-lsp` binary.

## Neovim
Copy `neovim/portex.lua` into your Neovim config (for example
`~/.config/nvim/lua/portex.lua`) and `require("portex")` from `init.lua`.
Works with the built-in LSP client, no plugin required.

## Emacs
Copy `emacs/portex.el` into your Emacs config and load it. Uses the
built-in Eglot client (Emacs 29+).

## Sublime Text
Install the "LSP" package from Package Control, then merge
`sublime/LSP.sublime-settings` into your LSP settings.

## Helix
Merge `helix/languages.toml` into `~/.config/helix/languages.toml`.

## Zed
Merge `zed/settings.json` into your Zed settings. Zed starts
`portex-lsp` for `.px` files through its generic LSP support.

## JetBrains IDEs (IntelliJ, PyCharm, WebStorm...)
Install the free **LSP4IJ** plugin, then follow `jetbrains/README.md`:
add a new language server named Portex with command `portex-lsp` and map
it to `*.px` files.

## Kate
Merge `kate/kate-lsp.json` into Kate's LSP client settings
(Settings → LSP Client → User Server Settings).

## Any other editor
If your editor supports LSP, the recipe is always the same:
- Server command: `portex-lsp` (stdio transport)
- File type / language id: `portex`
- File extension: `.px`
