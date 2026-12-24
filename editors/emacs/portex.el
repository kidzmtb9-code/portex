;;; portex.el --- Portex support for Emacs via Eglot (built-in, Emacs 29+)

(define-derived-mode portex-mode prog-mode "Portex"
  "Major mode for editing Portex (.px) files.")

(add-to-list 'auto-mode-alist '("\\.px\\'" . portex-mode))

(with-eval-after-load 'eglot
  (add-to-list 'eglot-server-programs
               '(portex-mode . ("portex-lsp"))))

(add-hook 'portex-mode-hook 'eglot-ensure)

(provide 'portex)
;;; portex.el ends here
