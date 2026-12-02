#!/usr/bin/env python3
"""Spot re-derivation (protocol V step 2, script 1.5).

Recomputes three numbers from the milestone report by a different code path
than the one that produced them, and compares with the anchors recorded in
``reports/F<n>.md`` under ``## Spot-check anchors`` (``key: value`` lines).
Exit 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_anchors(milestone: str) -> dict[str, str]:
    report = REPO_ROOT / "reports" / f"{milestone}.md"
    text = report.read_text(encoding="utf-8")
    section = text.split("## Spot-check anchors", 1)[1]
    anchors = {}
    for line in section.splitlines():
        match = re.match(r"^([a-z0-9_]+):\s*(.+?)\s*$", line)
        if match:
            anchors[match.group(1)] = match.group(2)
    return anchors


def count_vendor_files() -> int:
    vendor = REPO_ROOT / "docmind_ft" / "vendor"
    return sum(
        1
        for entry in vendor.iterdir()
        if entry.is_file() and entry.suffix == ".py" and entry.name != "__init__.py"
    )


def count_pinned_requirements() -> int:
    req = REPO_ROOT / "requirements.txt"
    return sum(
        1
        for line in req.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    )


def count_collected_tests() -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return sum(1 for line in result.stdout.splitlines() if "::" in line and "test" in line)


def _evidence_bytes(path: Path) -> bytes:
    # Committed evidence ships gzipped; the ledger hash is over the raw
    # bytes, which decompress byte-identical (verified in P0-5).
    if path.is_file():
        return path.read_bytes()
    gz = path.with_suffix(path.suffix + ".gz")
    if gz.is_file():
        import gzip

        return gzip.decompress(gz.read_bytes())
    raise FileNotFoundError(f"neither {path} nor {gz} exists")


def count_jsonl_lines(path: Path) -> int:
    # Independent code path: count newline bytes in the raw file (not the
    # metrics module that produced the numbers).
    data = _evidence_bytes(path)
    n = data.count(b"\n")
    if data and not data.endswith(b"\n"):
        n += 1
    return n


def ledger_sha256(model: str, split: str) -> str:
    ledger = REPO_ROOT / "reports" / "test-eval-ledger.jsonl"
    for line in ledger.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("model") == model and entry.get("split") == split:
            return entry["sha256"]
    raise ValueError(f"no ledger line for {model}/{split}")


def recompute_file_sha256(path: Path) -> str:
    return hashlib.sha256(_evidence_bytes(path)).hexdigest()


CHECKS_F0 = {
    "vendor_file_count": count_vendor_files,
    "requirements_pinned_count": count_pinned_requirements,
    "tests_collected": count_collected_tests,
}

# F7 anchors (recomputed from raw files, not from the metrics module):
#   qtest_output_lines: lines in evaluation/results/ft_main_qtest.jsonl (400)
#   failure_log_lines: lines in evaluation/results/failure_log.jsonl (50)
#   ledger_sha256_ft_main_qtest: sha256 of ft_main_qtest.jsonl, must equal
#     the ledger line for (FT-main, qtest)
CHECKS_F7 = {
    "qtest_output_lines": lambda: count_jsonl_lines(
        REPO_ROOT / "evaluation" / "results" / "ft_main_qtest.jsonl"
    ),
    "failure_log_lines": lambda: count_jsonl_lines(
        REPO_ROOT / "evaluation" / "results" / "failure_log.jsonl"
    ),
    "ledger_sha256_ft_main_qtest": lambda: recompute_file_sha256(
        REPO_ROOT / "evaluation" / "results" / "ft_main_qtest.jsonl"
    ),
}


def run_checks(milestone: str, checks: dict) -> int:
    anchors = parse_anchors(milestone)
    failures = 0
    for name, fn in checks.items():
        recomputed = str(fn())
        anchor = anchors.get(name)
        match = anchor is not None and anchor == recomputed
        print(f"{name}: report={anchor} recomputed={recomputed} match={match}")
        if not match:
            failures += 1
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--milestone", required=True)
    args = parser.parse_args()
    if args.milestone == "F0":
        anchors = parse_anchors(args.milestone)
        failures = 0
        for name, fn in CHECKS_F0.items():
            recomputed = fn()
            anchor = anchors.get(name)
            match = anchor is not None and int(anchor) == recomputed
            print(f"{name}: report={anchor} recomputed={recomputed} match={match}")
            if not match:
                failures += 1
        # Cross-check: provenance entries must equal the vendor file count.
        prov = json.loads(
            (REPO_ROOT / "docmind_ft" / "vendor" / "PROVENANCE.json").read_text(encoding="utf-8")
        )
        n_prov = len(prov["files"])
        n_disk = count_vendor_files()
        print(f"provenance entries={n_prov} vendor files on disk={n_disk}")
        if n_prov != n_disk:
            failures += 1
        if failures:
            print(f"spotcheck FAILED ({failures} mismatch(es))")
            return 1
        print("spotcheck PASSED")
        return 0
    if args.milestone == "F7":
        failures = run_checks(args.milestone, CHECKS_F7)
        # Cross-check: the recomputed qtest hash must equal the ledger line.
        ledger = ledger_sha256("FT-main", "qtest")
        recomputed = recompute_file_sha256(
            REPO_ROOT / "evaluation" / "results" / "ft_main_qtest.jsonl"
        )
        match = ledger == recomputed
        print(
            f"ledger ft_main/qtest: ledger={ledger[:12]}... "
            f"recomputed={recomputed[:12]}... match={match}"
        )
        if not match:
            failures += 1
        if failures:
            print(f"spotcheck FAILED ({failures} mismatch(es))")
            return 1
        print("spotcheck PASSED")
        return 0
    print(f"spotcheck: milestone {args.milestone} not implemented yet")
    return 2


if __name__ == "__main__":
    sys.exit(main())
