"""Tests for scripts/sync_readme.py (F7.1 drift test) and
scripts/check_claims.py (F7.3, gate I6)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run_script(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PY, str(REPO_ROOT / "scripts" / script), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


def test_readme_results_block_matches_sources():
    """The generated block in README.md must match evaluation/results/*.json."""
    result = run_script("sync_readme.py", "--check")
    assert result.returncode == 0, result.stdout + result.stderr


def test_readme_has_results_markers():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "<!-- RESULTS:BEGIN -->" in text
    assert "<!-- RESULTS:END -->" in text
    block = text.split("<!-- RESULTS:BEGIN -->")[1].split("<!-- RESULTS:END -->")[0]
    assert "HY6" in block and "refuted" in block.lower()
    assert "HY1" in block and "confirmed" in block.lower()


def test_claims_check_passes():
    result = run_script("check_claims.py")
    assert result.returncode == 0, result.stdout + result.stderr


def test_claims_check_catches_forbidden_phrase():
    from scripts.check_claims import check_forbidden

    violations = check_forbidden(
        Path("README.md"), "This model is state of the art and production-ready."
    )
    assert len(violations) == 2


def test_claims_check_allows_paired_beats():
    from scripts.check_claims import check_forbidden

    ok = check_forbidden(
        Path("README.md"),
        "| FT-main | beats B1 by 0.027 [0.000, 0.058] on Q-TEST |",
    )
    assert ok == []
    bad = check_forbidden(Path("README.md"), "FT-main beats B1 on every set.")
    assert len(bad) == 1


def test_claims_check_requires_hypothesis_outcome():
    from scripts.check_claims import check_hypotheses

    bad = check_hypotheses(Path("README.md"), "HY2 was measured on Q-TEST.\n")
    assert len(bad) == 1
    ok = check_hypotheses(Path("README.md"), "HY2 is refuted on Q-TEST.\n")
    assert ok == []


@pytest.mark.parametrize("value", ["57 of 85", "0.338", "86.5%"])
def test_claims_numbers_must_be_in_facts(value: str):
    from scripts.check_claims import check_numbers

    facts = (REPO_ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")
    assert value in facts, f"{value!r} must appear in docs/FACTS.md"
    violations = check_numbers(Path("README.md"), f"x {value} y", facts)
    assert violations == []
