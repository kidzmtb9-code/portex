# Portex Chat

A ChatGPT-like chat interface for Portex AI: sidebar with chat history,
conversation memory, typing indicator, and a message composer.

Open `index.html` in any browser. It currently runs a small demo brain
in the browser and answers questions about Portex. To connect your real
trained Portex model, deploy a small backend that loads a checkpoint
(`ai.load_pretrained` / `ai.load_quantized`) and answers with
`ai.generate_topk`, then replace `demoBrain()` with a `fetch()` call.
