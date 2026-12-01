"""P1 teacher-label noise audit: sample 100 trained items for verdicts.

Samples 100 rows from data/train_f4_2560.jsonl (the exact trained set),
excluding the 25 items audited in F1.3 (B:\\p8\\data\\work\\audit_sample.md),
seed 20261207. Joins the human reference answer from QASPER train and the
cited chunk texts, writes reports/teacher-audit-100.md (readable verdict
sheet; every 10th item from #5 is marked for Hamza's read) and
reports/teacher-audit-100.json (machine-readable).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = Path(r"B:\p8\data\work")
QASPER = Path(r"B:\p8\data\qasper")
SEED = 20261207
N = 100


def answer_text(ans: dict) -> str | None:
    a = ans["answer"]
    if a.get("unanswerable"):
        return None
    if a.get("yes_no") is not None:
        return "Yes." if a["yes_no"] else "No."
    spans = a.get("extractive_spans") or []
    if spans:
        return "; ".join(spans)
    return a.get("free_form_answer") or ""


def main() -> int:
    audit_md = (WORK / "audit_sample.md").read_text(encoding="utf-8")
    audited = set(re.findall(r"^## \d+\. ([0-9a-f]{40})", audit_md, flags=re.M))
    print(f"previously audited: {len(audited)}")

    rows = [
        json.loads(line)
        for line in (REPO / "data" / "train_f4_2560.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pool = [r for r in rows if r["meta"]["question_id"] not in audited]
    print(f"trained rows: {len(rows)}, pool after exclusion: {len(pool)}")
    sample = random.Random(SEED).sample(pool, N)

    teacher_ctx = {}
    for line in (WORK / "teacher_out.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            teacher_ctx[r["question_id"]] = r.get("context_chunk_ids", [])

    chunks = {}
    for line in (WORK / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            chunks[c["chunk_id"]] = c["text"]

    train = json.loads((QASPER / "qasper-train-v0.3.json").read_text(encoding="utf-8"))
    qmap = {}
    for paper in train.values():
        for qa in paper.get("qas", []):
            refs = [t for t in (answer_text(a) for a in qa.get("answers", [])) if t]
            qmap[qa["question_id"]] = {
                "question": qa["question"],
                "reference": refs[0] if refs else "UNANSWERABLE",
            }

    items = []
    out = [f"# Teacher-label audit: 100 trained items (seed {SEED})", ""]
    out.append("Verdict per item: PASS, or DEFECT with kind (wrong-answer,")
    out.append("unsupported-citation, wrong-abstention, format). Items marked")
    out.append("HAMZA READ are the 10 for Hamza's own read.")
    out.append("")
    for i, r in enumerate(sample, 1):
        qid = r["meta"]["question_id"]
        info = qmap.get(qid, {"question": "NOT FOUND", "reference": "NOT FOUND"})
        raw_completion = r["completion"]
        if isinstance(raw_completion, list):
            completion = next(
                (m.get("content", "") for m in raw_completion if m.get("role") == "assistant"),
                "",
            )
        else:
            completion = str(raw_completion)
        ctx = teacher_ctx.get(qid, [])
        cites = sorted({int(n) for n in re.findall(r"\[c(\d+)\]", completion)})
        cited = []
        for n in cites:
            cid = ctx[n - 1] if 1 <= n <= len(ctx) else f"INVALID:c{n}"
            cited.append({"marker": f"[c{n}]", "chunk_id": cid, "text": chunks.get(cid, "")})
        hamza = i % 10 == 5
        items.append(
            {
                "n": i,
                "question_id": qid,
                "paper_id": r["meta"]["paper_id"],
                "answer_type": r["meta"]["answer_type"],
                "case": r["meta"]["case"],
                "branch": r["meta"]["branch"],
                "question": info["question"],
                "reference": info["reference"],
                "teacher": completion,
                "cited": cited,
                "hamza_read": hamza,
            }
        )
        out.append(f"## {i}. {qid}" + (" — HAMZA READ" if hamza else ""))
        meta = r["meta"]
        out.append(f"Type: {meta['answer_type']} | Case: {meta['case']} | Branch: {meta['branch']}")
        out.append(f"Q: {info['question']}")
        out.append(f"Reference: {info['reference']}")
        out.append(f"Teacher: {completion}")
        for c in cited:
            out.append(f"Cited {c['marker']} {c['chunk_id']}: {c['text']}")
        out.append("Verdict: ")
        out.append("")

    md_path = REPO / "reports" / "teacher-audit-100.md"
    md_path.write_text("\n".join(out), encoding="utf-8")
    json_path = REPO / "reports" / "teacher-audit-100.json"
    json_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    print(f"wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
