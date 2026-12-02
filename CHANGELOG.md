# Changelog

## Unreleased

### Added

- Hugging Face publication of the adapter (2026-12-02):
  `HamzaAhmedSharif/Llama-3.2-3B-DocMind-Grounded-QLoRA`, uploaded by the
  manual `publish-hf` workflow from the v1.0.0 release assets.

### Fixed

- Model card license section: adapter weights are under the Llama 3.2
  Community License (the card briefly said MIT, contradicting its own
  header and the LICENSE file).

## 1.0.0 — 2026-12-02

Recruiter-polish release. No metric, gate, split, or test-output changes;
documentation, packaging, and presentation only.

- License model corrected and made explicit: code MIT, adapter weights
  Llama 3.2 Community License (`LICENSE-LLAMA`, `LICENSES.md`); real
  "Built with Llama" notices replace placeholders.
- `docs/RELEASE-STATUS.md` is the single source of truth for publication
  status; stale status strings removed everywhere else.
- README first screen rewritten: headline results table and figure
  (generated from the result JSONs), pipeline diagram, two-minute CPU
  quickstart, repository map, skills list.
- Results table fixes: duplicate heading removed, unescaped pipes
  escaped (guarded by a new `check_claims.py` rule), half-up rounding
  aligned with `docs/FACTS.md`.
- Plain `pytest -q` works out of the box (`--basetemp` default).
- Ledger count corrected to 13 (includes the two F6.4 service-path
  entries); model card now reports key-fact coverage.
- Packaging: full `pyproject.toml` metadata, `CITATION.cff`, dev
  requirements split; CI now runs the claims check, README sync check,
  figure regeneration check, a Python 3.10/3.12 matrix, and a Windows
  job for the detached-runner tests.

## Post-hoc corrections — 2026-12-01

- Abstention measurement correction †: the vendored refusal regex
  counted negation phrases as refusals. Corrected rules (primary,
  strict) recomputed from the sealed raw outputs; HY3 stays refuted
  (over-refusal above cap), HY1 stays confirmed.
- Deployment remediation †: the F6 GGUF lacked RoPE metadata
  (`llama.rope.freq_base`, `rope_freqs.weight`) because Ollama's
  importer read pre-5.x config keys. Rebuilt q8_0 meets both HY6
  thresholds on Q-DEV; HY6 stays refuted as filed.
- P1 measurements: 2560-token cutoff selection bias quantified;
  teacher-label noise audited (4 defects in 100, all unsupported
  citations); F6.4 service-path evaluation run through the unchanged
  Project 7 service.

## 0.1.0 — 2026-11-27

Project complete (F0–F7). QLoRA fine-tune of Llama 3.2 3B Instruct
(180 steps, 1,318 rows) evaluated on sealed Q-TEST/HOLD/PAPER16 sets:
HY1 and HY5 confirmed; HY2, HY3, HY4, HY6 refuted as pre-registered.
