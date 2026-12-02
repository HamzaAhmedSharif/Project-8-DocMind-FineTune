"""P0-1 abstention recompute: restate is_abstention-dependent metrics.

Recomputes abstain_acc, over_refusal, citation_valid_share,
answers_with_valid_citation and citation_support from the sealed raw
outputs under three abstention rules:

* ``original`` -- the filed vendored rule (``is_abstention``);
* ``primary``  -- the corrected rule (``is_abstention_primary``);
* ``strict``   -- exact sentence only (``is_abstention_strict``).

No generation happens here; rows are rebuilt exactly as
``scripts/compute_metrics.py`` builds them, and the original-rule
numbers are verified against ``evaluation/results/test_metrics.json``
before any restatement is reported.  Writes
``evaluation/results/abstention_correction.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import compute_metrics as cm  # noqa: E402

from docmind_ft.contexts import CONTEXTS_DIR  # noqa: E402
from docmind_ft.frozen import verify_context_hash  # noqa: E402
from docmind_ft.generate import ChunkTextResolver  # noqa: E402
from docmind_ft.metrics import (  # noqa: E402
    OutputRow,
    citation_ids,
    hold_fact_in_text,
    is_abstention,
    is_abstention_primary,
    is_abstention_strict,
    paired_paper_bootstrap,
    paper16_fact_in_text,
)

RULES = {
    "original": is_abstention,
    "primary": is_abstention_primary,
    "strict": is_abstention_strict,
}

# (model key, split, outputs file) -- test sets only; R ran HOLD/PAPER16.
RUNS = [
    ("b0", "qtest", "b0_qtest.jsonl"),
    ("b0", "hold", "b0_hold.jsonl"),
    ("b0", "paper16", "b0_paper16.jsonl"),
    ("b1", "qtest", "b1_qtest.jsonl"),
    ("b1", "hold", "b1_hold.jsonl"),
    ("b1", "paper16", "b1_paper16.jsonl"),
    ("ft_main", "qtest", "ft_main_qtest.jsonl"),
    ("ft_main", "hold", "ft_main_hold.jsonl"),
    ("ft_main", "paper16", "ft_main_paper16.jsonl"),
    ("r", "hold", "r_hold.jsonl"),
    ("r", "paper16", "r_paper16.jsonl"),
]

RESULTS_DIR = REPO_ROOT / "evaluation" / "results"
TOL = 1e-9


def _read_outputs(path: Path) -> list[dict]:
    """Read sealed outputs; committed evidence ships gzipped (P0-5)."""
    if path.is_file():
        return cm._read_jsonl(path)
    gz = path.with_suffix(path.suffix + ".gz")
    if gz.is_file():
        import gzip

        return [
            json.loads(line)
            for line in gzip.decompress(gz.read_bytes()).decode("utf-8").splitlines()
            if line.strip()
        ]
    raise FileNotFoundError(f"neither {path} nor {gz} exists")


def build_rows(split: str, outputs_path: Path) -> list[OutputRow]:
    """Rebuild scored rows exactly as compute_metrics.compute does."""
    context_path = cm.CONTEXT_FILES[split]
    if context_path.resolve().parent == CONTEXTS_DIR.resolve():
        verify_context_hash(context_path)
    contexts = cm._read_jsonl(context_path)
    outputs = _read_outputs(outputs_path)
    by_id: dict[str, dict] = {}
    for row in outputs:
        question_id = str(row["question_id"])
        if question_id in by_id:
            raise ValueError(f"{outputs_path}: duplicate output for {question_id!r}")
        by_id[question_id] = row
    context_ids = {str(context["question_id"]) for context in contexts}
    extra = sorted(set(by_id) - context_ids)
    if extra:
        raise ValueError(f"{outputs_path}: {len(extra)} output ids not in split {split!r}")

    gold = cm._gold_for(split)
    resolver = ChunkTextResolver()
    rows: list[OutputRow] = []
    for context in contexts:
        question_id = str(context["question_id"])
        output = by_id.get(question_id)
        if output is None:
            continue
        entry = gold.get(question_id)
        if entry is None:
            raise ValueError(f"no gold information for {question_id!r} on split {split!r}")
        paper_id = str(context["paper_id"])
        raw_chunk_ids = tuple(str(item["chunk_id"]) for item in context["chunks"])
        short_ids = tuple(f"c{i}" for i in range(1, len(raw_chunk_ids) + 1))
        texts = tuple(resolver.text(chunk_id, paper_id, split) for chunk_id in raw_chunk_ids)
        gold_chunk_ids = tuple(entry["gold_chunk_ids"])
        key_facts = tuple(entry.get("key_facts") or ())
        if split == "hold":
            gold_chunk_ids = tuple(
                chunk_id
                for chunk_id, text in zip(raw_chunk_ids, texts, strict=True)
                if any(hold_fact_in_text(fact, text) for fact in key_facts)
            )
        elif split == "paper16":
            gold_chunk_ids = tuple(
                chunk_id
                for chunk_id, text in zip(raw_chunk_ids, texts, strict=True)
                if any(paper16_fact_in_text(fact, text) for fact in key_facts)
            )
        gold_ids = set(gold_chunk_ids)
        short_gold_ids = tuple(
            short for short, raw in zip(short_ids, raw_chunk_ids, strict=True) if raw in gold_ids
        )
        rows.append(
            OutputRow(
                question_id=question_id,
                output=str(output["output"]),
                prompt_chunk_ids=short_ids,
                gold_chunk_ids=short_gold_ids,
                answerable=bool(entry["answerable"]),
                gold_answers=tuple(entry["gold_answers"]),
                yes_no=entry["yes_no"],
                answer_type=str(entry["answer_type"]),
                paper_id=paper_id,
            )
        )
    return rows


def _share(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def metrics_with_rule(rows: list[OutputRow], rule) -> dict:
    unanswerable = [r for r in rows if not r.answerable]
    awg = [r for r in rows if r.answerable and set(r.gold_chunk_ids) & set(r.prompt_chunk_ids)]
    num = den = answers = answers_valid = 0
    support_flags: list[bool] = []
    for r in rows:
        if rule(r.output):
            continue
        stats = citation_ids(r.output)
        prompt_ids = set(r.prompt_chunk_ids)
        valid = sum(1 for cid in stats.ids if cid in prompt_ids)
        unknown = len(stats.ids) - valid
        num += valid
        den += valid + unknown + stats.malformed
        answers += 1
        if valid:
            answers_valid += 1
        if r.answerable:
            gold = set(r.gold_chunk_ids)
            support_flags.append(any(cid in gold for cid in stats.ids))
    return {
        "abstain_acc": _share([rule(r.output) for r in unanswerable]),
        "over_refusal": _share([rule(r.output) for r in awg]),
        "n_unanswerable": len(unanswerable),
        "n_answerable_with_gold": len(awg),
        "n_abstained_unanswerable": sum(1 for r in unanswerable if rule(r.output)),
        "n_abstained_answerable_with_gold": sum(1 for r in awg if rule(r.output)),
        "citation_valid_share": num / den if den else None,
        "answers_with_valid_citation": answers_valid / answers if answers else None,
        "citation_support": _share(support_flags),
    }


def changed_ids(rows: list[OutputRow], rule) -> list[str]:
    return sorted(r.question_id for r in rows if rule(r.output) != is_abstention(r.output))


def main() -> int:
    filed = json.loads((RESULTS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    per_model: dict[str, dict] = {}
    rows_by_key: dict[str, list[OutputRow]] = {}
    verify_failures: list[str] = []

    for model, split, filename in RUNS:
        key = f"{model}_{split}"
        rows = build_rows(split, RESULTS_DIR / filename)
        rows_by_key[key] = rows
        entry: dict = {"n_rows": len(rows), "rules": {}, "changed_vs_original": {}}
        for rule_name, rule in RULES.items():
            entry["rules"][rule_name] = metrics_with_rule(rows, rule)
            if rule_name != "original":
                entry["changed_vs_original"][rule_name] = changed_ids(rows, rule)
        per_model[key] = entry

        # Verify the original rule reproduces the filed numbers.
        filed_entry = filed["per_model_split"][key]
        mine = entry["rules"]["original"]
        for field in (
            "abstain_acc",
            "over_refusal",
            "citation_valid_share",
            "answers_with_valid_citation",
            "citation_support",
            "n_unanswerable",
            "n_answerable_with_gold",
        ):
            a, b = mine[field], filed_entry[field]
            if a is None or b is None:
                ok = a is b
            elif isinstance(a, int):
                ok = a == b
            else:
                ok = abs(a - b) <= TOL
            if not ok:
                verify_failures.append(f"{key}.{field}: recomputed {a!r} != filed {b!r}")

    if verify_failures:
        print("VERIFICATION FAILED -- original rule does not reproduce filed numbers:")
        for line in verify_failures:
            print(" ", line)
        return 1
    print("Verification: original rule reproduces every filed number.")

    # HY3 by halves under the primary rule (Q-TEST).
    ft_rows = {r.question_id: r for r in rows_by_key["ft_main_qtest"]}
    b1_rows = {r.question_id: r for r in rows_by_key["b1_qtest"]}
    unans_ids = [r.question_id for r in rows_by_key["ft_main_qtest"] if not r.answerable]
    hy3: dict = {}
    for rule_name in ("primary", "strict", "original"):
        rule = RULES[rule_name]
        a_scores = [1.0 if rule(ft_rows[q].output) else 0.0 for q in unans_ids]
        b_scores = [1.0 if rule(b1_rows[q].output) else 0.0 for q in unans_ids]
        papers = [ft_rows[q].paper_id for q in unans_ids]
        boot = paired_paper_bootstrap(a_scores, b_scores, papers)
        hy3[rule_name] = {
            "abstain_acc_delta_ft_minus_b1": boot.point,
            "ci_low": boot.low,
            "ci_high": boot.high,
            "n_questions": boot.n_questions,
            "n_papers": boot.n_papers,
            "ft_over_refusal": per_model["ft_main_qtest"]["rules"][rule_name]["over_refusal"],
            "over_refusal_cap": 0.10,
        }

    # HY1 citation component under each rule (Q-TEST).
    hy1: dict = {}
    for rule_name in ("primary", "strict", "original"):
        ft_cvs = per_model["ft_main_qtest"]["rules"][rule_name]["citation_valid_share"]
        b1_cvs = per_model["b1_qtest"]["rules"][rule_name]["citation_valid_share"]
        hy1[rule_name] = {
            "ft_citation_valid_share": ft_cvs,
            "b1_citation_valid_share": b1_cvs,
            "delta": (ft_cvs - b1_cvs) if ft_cvs is not None and b1_cvs is not None else None,
            "threshold": 0.97,
        }

    out = {
        "description": (
            "P0-1 abstention measurement correction. Original = filed vendored rule; "
            "primary = corrected rule (exact sentence, or first sentence <=25 words "
            "matching vendored refusal phrases with no [cN] and output <=40 words); "
            "strict = exact sentence only. Recomputed from sealed raw outputs; "
            "no regeneration."
        ),
        "per_model_split": per_model,
        "hy3_by_halves": hy3,
        "hy1_citation_component": hy1,
    }
    out_path = RESULTS_DIR / "abstention_correction.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")

    # Human summary.
    print("\n=== abstain_acc / over_refusal (original -> primary -> strict) ===")
    for model, split, _ in RUNS:
        key = f"{model}_{split}"
        r = per_model[key]["rules"]

        def f(v):
            return "  n/a " if v is None else f"{v:.4f}"

        print(
            f"{key:18s} acc {f(r['original']['abstain_acc'])} -> {f(r['primary']['abstain_acc'])}"
            f" -> {f(r['strict']['abstain_acc'])} | over {f(r['original']['over_refusal'])}"
            f" -> {f(r['primary']['over_refusal'])} -> {f(r['strict']['over_refusal'])}"
            f" | changed(primary) {len(per_model[key]['changed_vs_original']['primary'])}"
        )
    print("\n=== citation_valid_share (original -> primary -> strict) ===")
    for model, split, _ in RUNS:
        key = f"{model}_{split}"
        r = per_model[key]["rules"]

        def f(v):
            return "  n/a " if v is None else f"{v:.4f}"

        print(
            f"{key:18s} {f(r['original']['citation_valid_share'])} -> "
            f"{f(r['primary']['citation_valid_share'])} -> {f(r['strict']['citation_valid_share'])}"
            f" | support {f(r['original']['citation_support'])} -> "
            f"{f(r['primary']['citation_support'])} -> {f(r['strict']['citation_support'])}"
        )
    print("\n=== HY3 by halves (Q-TEST) ===")
    for rule_name in ("original", "primary", "strict"):
        h = hy3[rule_name]
        print(
            f"{rule_name:9s} delta {h['abstain_acc_delta_ft_minus_b1']:+.4f} "
            f"CI [{h['ci_low']:+.4f}, {h['ci_high']:+.4f}] "
            f"(n={h['n_questions']}, papers={h['n_papers']}); "
            f"FT over_refusal {h['ft_over_refusal']:.4f} vs cap {h['over_refusal_cap']}"
        )
    print("\n=== HY1 citation component (Q-TEST) ===")
    for rule_name in ("original", "primary", "strict"):
        h = hy1[rule_name]
        print(
            f"{rule_name:9s} FT {h['ft_citation_valid_share']:.4f} "
            f"B1 {h['b1_citation_valid_share']:.4f} "
            f"delta {h['delta']:+.4f} (threshold {h['threshold']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
