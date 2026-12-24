# Portex in JetBrains IDEs

Works in IntelliJ IDEA, PyCharm, WebStorm, and other JetBrains IDEs
through the free **LSP4IJ** plugin.

1. Open Settings → Plugins → Marketplace, install **LSP4IJ**, restart.
2. Open Settings → Languages & Frameworks → Language Servers.
3. Click **+** to add a new server:
   - Name: `Portex`
   - Command: `portex-lsp` (full path if it is not on your PATH)
4. In the server's **Mappings** tab, add a file name pattern mapping:
   - Pattern: `*.px`
   - Language ID: `portex`
5. Open any `.px` file. Autocomplete, hover, diagnostics, and
   go-to-definition come from `portex-lsp`.
