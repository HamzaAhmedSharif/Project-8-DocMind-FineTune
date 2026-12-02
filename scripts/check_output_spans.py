"""25-word span check for evidence outputs (P0-5).

Scans raw model outputs for any run of 25 consecutive words copied from
the HOLD / PAPER16 source papers. An output file with a hit is not
committed as content (only its SHA-256 is recorded in
reports/hashes.json). Q-TEST/Q-DEV outputs are QASPER-derived (CC BY
4.0) and need no check, but are scanned too for completeness; hits
there do not block committing.

Usage: python scripts/check_output_spans.py [--strict]
"""

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPAN = 25
PAGE_DIRS = [Path(r"B:\p8\data\holdout"), Path(r"B:\p8\data\paper16")]
RESULTS = REPO / "evaluation" / "results"


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def shingles(ws: list[str]) -> set[tuple[str, ...]]:
    return {tuple(ws[i : i + SPAN]) for i in range(len(ws) - SPAN + 1)}


def longest_run(ws: list[str], ref: set[tuple[str, ...]]) -> int:
    best = 0
    run = 0
    for i in range(len(ws) - SPAN + 1):
        if tuple(ws[i : i + SPAN]) in ref:
            run = SPAN if run == 0 else run + 1
            best = max(best, run)
        else:
            run = 0
    return best


def main() -> int:
    strict = "--strict" in sys.argv
    ref: set[tuple[str, ...]] = set()
    papers = 0
    for d in PAGE_DIRS:
        for f in sorted(d.glob("*.pages.json")):
            pages = json.loads(f.read_text(encoding="utf-8"))
            text = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in pages)
            ref |= shingles(words(text))
            papers += 1
    print(f"reference: {papers} papers, {len(ref)} {SPAN}-word shingles")

    blocked = []
    files = sorted(RESULTS.glob("*.jsonl")) + sorted(RESULTS.glob("*.jsonl.gz"))
    for f in files:
        if f.name == "failure_log.jsonl":
            continue
        hits = 0
        rows = 0
        worst = 0
        worst_id = ""
        if f.suffix == ".gz":
            import gzip

            lines = gzip.decompress(f.read_bytes()).decode("utf-8").splitlines()
        else:
            lines = f.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            ws = words(row.get("output", ""))
            run = longest_run(ws, ref)
            if run >= SPAN:
                hits += 1
                if run > worst:
                    worst = run
                    worst_id = row.get("question_id", "?")
        tag = "BLOCKED" if hits else "clear"
        if hits:
            blocked.append(f.name)
        print(f"{f.name}: rows={rows} hit_rows={hits} longest={worst} worst_id={worst_id} -> {tag}")
    print(f"blocked files: {blocked}")
    return 1 if (strict and blocked) else 0


if __name__ == "__main__":
    raise SystemExit(main())
