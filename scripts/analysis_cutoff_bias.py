"""Measure the selection bias of the F4 2560-token training-data filter.

Compares the 126 rows dropped by the filter with the 1,318 kept rows, using
the released files in data_release/ (the exact trained set and its parent).
Prints the table recorded in docs/DATA.md and docs/FACTS.md.
"""

from __future__ import annotations

import gzip
import json
import statistics
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data_release"


def load(name: str) -> list[dict]:
    with gzip.open(BASE / name, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def words(text: str) -> int:
    return len(str(text).split())


def summarize(name: str, rows: list[dict]) -> float:
    cw = [words(r["completion"]) for r in rows]
    types = Counter(r["meta"]["answer_type"] for r in rows)
    n = len(rows)
    print(f"{name}: n={n}")
    print(f"  completion words: mean={statistics.mean(cw):.1f} median={statistics.median(cw):.1f}")
    for t, c in sorted(types.items()):
        print(f"  type {t}: {c} ({c / n:.1%})")
    return statistics.mean(cw)


def main() -> int:
    full = load("train.jsonl.gz")
    kept = load("train_f4_2560.jsonl.gz")
    kept_ids = {r["meta"]["question_id"] for r in kept}
    dropped = [r for r in full if r["meta"]["question_id"] not in kept_ids]
    print(f"full={len(full)} kept={len(kept)} dropped={len(dropped)}")
    kept_mean = summarize("KEPT (2560)", kept)
    drop_mean = summarize("DROPPED", dropped)
    print(
        f"completion-words ratio dropped/kept: {drop_mean / kept_mean:.3f} "
        f"({(drop_mean / kept_mean - 1) * 100:+.1f}%)"
    )
    for case in ("A", "U"):
        total = sum(1 for r in full if r["meta"]["case"] == case)
        gone = sum(1 for r in dropped if r["meta"]["case"] == case)
        print(f"case {case}: dropped {gone} of {total} ({gone / total:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
