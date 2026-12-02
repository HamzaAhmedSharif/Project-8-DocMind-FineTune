# Cross-platform task runner (https://github.com/casey/just).
# Windows: scripts/check.ps1 runs the same checks without just.

check:
    python -m ruff check .
    python -m ruff format --check .
    python -m pytest -q
    python scripts/check_gates.py --verify-freeze
    python scripts/check_vendor.py --offline
    python scripts/sync_readme.py --check
    python scripts/check_claims.py

test:
    python -m pytest -q

figure:
    python scripts/make_results_figure.py

verify:
    python scripts/spotcheck.py --milestone F7
