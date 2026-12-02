# Release status

Single source of truth for publication status. Every other document
points here instead of restating status.

- **Adapter**: trained and packaged in `release/hf/` (adapter weights,
  config, model card, licenses). The weights file is not committed to
  git; it ships with the GitHub Release and the Hugging Face model repo.
- **GitHub Release**: v1.0.0 — see the repository Releases page.
- **Hugging Face**: publication of
  `HamzaAhmedSharif/Llama-3.2-3B-DocMind-Grounded-QLoRA` is **pending**
  (2026-12-02). Until this file says otherwise, the model card in
  `release/hf/` is the prepared card, not a live page.
- **Reference artifact**: the HF adapter (PEFT) is the reference for all
  reported results; the Ollama q8_0 deployment is a post-hoc remediation
  verified on Q-DEV (see `docs/EVALUATION.md`).
