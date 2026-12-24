-- Portex support for Neovim (built-in LSP client, no plugin needed)
vim.filetype.add({ extension = { px = "portex" } })

vim.api.nvim_create_autocmd("FileType", {
  pattern = "portex",
  callback = function(args)
    vim.lsp.start({
      name = "portex-lsp",
      cmd = { "portex-lsp" },
      root_dir = vim.fs.dirname(
        vim.fs.find({ "Cargo.toml", ".git" }, { upward = true, path = args.file })[1]
      ) or vim.fn.getcwd(),
    })
  end,
})
