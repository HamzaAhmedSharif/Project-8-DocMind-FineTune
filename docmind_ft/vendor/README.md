# Vendored Project 7 code

Verbatim copies of Project 7 (DocMind Service) modules, vendored so the
fine-tune trains and is scored against the exact prompt, scoring, and
guardrail behavior of the production service. Do not edit these files:
`scripts/check_vendor.py` verifies them byte-for-byte against
`PROVENANCE.json` (source commit and per-file SHA-256), and CI fails on
any drift. Lint and format exclude this directory for the same reason.
