#!/usr/bin/env python3
"""Claims check (script 3.14, F7.3; gate I6).

Fails on:
  1. A forbidden phrase of 3.14 in README.md or the claim docs:
     "state of the art", "production-ready", "production grade",
     "reduces hallucination", "beats", "outperforms" (the last two only
     outside a table row that carries a paired interval and the set names).
  2. A percentage, a "k of n" number, or a 3-4 decimal metric value
     (0.xxx) in README.md or the claim docs that does not appear verbatim
     in docs/FACTS.md.
  3. A post-hoc change (evaluation/post_hoc_changes.json) whose dagger
     marker is missing from any file listed in its "marked_in".
  4. A mention of a hypothesis (HY1-HY6) in a paragraph that does not
     also state its outcome word (confirmed / refuted / not-evaluated-here).

Scope: README.md and docs/ARCHITECTURE.md, docs/DATA.md, docs/TRAINING.md,
docs/EVALUATION.md, docs/MODEL_CARD.md, docs/OPERATIONS.md, docs/P9-HANDOFF.md.
docs/FACTS.md is the source of truth (not scanned); docs/LEARNING.md is a
personal learning log, not a claims surface (not scanned).
Exit 0 when clean, 1 with a violation list otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FACTS = REPO_ROOT / "docs" / "FACTS.md"
POST_HOC = REPO_ROOT / "evaluation" / "post_hoc_changes.json"

SCANNED = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "ARCHITECTURE.md",
    REPO_ROOT / "docs" / "DATA.md",
    REPO_ROOT / "docs" / "TRAINING.md",
    REPO_ROOT / "docs" / "EVALUATION.md",
    REPO_ROOT / "docs" / "MODEL_CARD.md",
    REPO_ROOT / "docs" / "OPERATIONS.md",
    REPO_ROOT / "docs" / "P9-HANDOFF.md",
    REPO_ROOT / "release" / "hf" / "README.md",
]

FORBIDDEN_ALWAYS = (
    "state of the art",
    "production-ready",
    "production grade",
    "reduces hallucination",
)
FORBIDDEN_PAIRED = ("beats", "outperforms")
SET_NAMES = ("Q-TEST", "HOLD", "PAPER16", "Q-DEV", "qtest", "hold", "paper16", "dev")
OUTCOME_WORDS = ("confirmed", "refuted", "not-evaluated-here")
HY_RE = re.compile(r"\bHY[1-6]\b")
PCT_RE = re.compile(r"\b\d+(?:\.\d+)?%")
K_OF_N_RE = re.compile(r"(?<![\d,])\d+\s+of\s+\d+(?![\d,])")
DECIMAL_RE = re.compile(r"\b0\.\d{3,4}\b")


def check_forbidden(path: Path, text: str) -> list[str]:
    violations = []
    # Quoted model outputs (multi-line double-quoted strings, e.g. the
    # verbatim answers in docs/EVALUATION.md) are evidence, not claims;
    # skip them. Quote state resets at a blank line or a heading.
    in_quote = False
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            in_quote = False
            continue
        n_quotes = line.count('"') - line.count('\\"')
        line_in_quote = in_quote
        if n_quotes % 2 == 1:
            in_quote = not in_quote
        if line_in_quote or stripped.startswith('"'):
            continue
        low = line.lower()
        for phrase in FORBIDDEN_ALWAYS:
            if phrase in low:
                violations.append(f"{path.name}:{lineno}: forbidden phrase '{phrase}'")
        for word in FORBIDDEN_PAIRED:
            if re.search(rf"\b{word}\b", low):
                has_interval = "[" in line and "]" in line
                has_set = any(name in line for name in SET_NAMES)
                if not (has_interval and has_set):
                    violations.append(
                        f"{path.name}:{lineno}: '{word}' outside a table row with a "
                        "paired interval and set names"
                    )
    return violations


def check_numbers(path: Path, text: str, facts_text: str) -> list[str]:
    violations = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        for pattern, label in (
            (PCT_RE, "percentage"),
            (K_OF_N_RE, "'k of n'"),
            (DECIMAL_RE, "metric value"),
        ):
            for match in pattern.finditer(line):
                value = match.group(0)
                # Normalise "57 of 85" spacing so "57  of  85" still matches.
                key = re.sub(r"\s+", " ", value)
                if key in seen:
                    continue
                seen.add(key)
                if key not in facts_text and value not in facts_text:
                    violations.append(
                        f"{path.name}:{lineno}: {label} '{value}' not in docs/FACTS.md"
                    )
    return violations


def check_hypotheses(path: Path, text: str) -> list[str]:
    violations = []
    # Paragraphs are blank-line separated blocks; a table row is its own line.
    paragraphs = re.split(r"\n\s*\n", text)
    lineno = 1
    for para in paragraphs:
        para_lines = para.splitlines()
        if HY_RE.search(para):
            low = para.lower()
            if not any(word in low for word in OUTCOME_WORDS):
                violations.append(
                    f"{path.name}:{lineno}: hypothesis mentioned without an outcome "
                    "word (confirmed / refuted / not-evaluated-here)"
                )
        lineno += len(para_lines) + 1
    return violations


def check_post_hoc() -> list[str]:
    violations = []
    if not POST_HOC.is_file():
        return ["evaluation/post_hoc_changes.json missing"]
    record = json.loads(POST_HOC.read_text(encoding="utf-8"))
    for change in record.get("changes", []):
        marker = change.get("marker_text", "")
        for rel in change.get("marked_in", []):
            path = REPO_ROOT / rel
            if not path.is_file():
                violations.append(f"post-hoc '{change.get('id')}': {rel} missing")
                continue
            text = path.read_text(encoding="utf-8")
            if "†" not in text:
                violations.append(f"post-hoc '{change.get('id')}': no dagger in {rel}")
            elif marker and marker not in text:
                violations.append(
                    f"post-hoc '{change.get('id')}': marker text '{marker}' missing in {rel}"
                )
    return violations


TABLE_PIPE_RE = re.compile(r"(?<!\\)\|[A-Za-z_][A-Za-z0-9_]*\|")


def check_table_pipes(path: Path, text: str) -> list[str]:
    out = []
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and TABLE_PIPE_RE.search(line):
            out.append(
                f"{path.relative_to(REPO_ROOT)}:{lineno}: unescaped |identifier| in table row "
                f"(escape as \\|identifier\\|): {line.strip()[:80]}"
            )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if not FACTS.is_file():
        print("FAIL: docs/FACTS.md missing")
        return 1
    facts_text = FACTS.read_text(encoding="utf-8")

    violations: list[str] = []
    for path in SCANNED:
        if not path.is_file():
            violations.append(f"{path.name} missing (scanned file not found)")
            continue
        text = path.read_text(encoding="utf-8")
        violations += check_forbidden(path, text)
        violations += check_numbers(path, text, facts_text)
        violations += check_hypotheses(path, text)
        violations += check_table_pipes(path, text)
    violations += check_post_hoc()

    if violations:
        print(f"claims check FAILED ({len(violations)} violation(s)):")
        for v in violations:
            print(f"  - {v}")
        return 1
    if not args.quiet:
        print("claims check OK (0 violations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
