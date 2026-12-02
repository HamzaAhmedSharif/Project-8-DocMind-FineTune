# Project 8 — Data

## QASPER v0.3

- Source: Allen Institute for AI, https://allenai.org/data/qasper
- License: CC BY 4.0. Attribution: Dasigi, P., Lo, K., Beltagy, I.,
  Cohan, A., Smith, N. A., & Gardner, M. (2021). A Dataset of
  Information-Seeking Questions and Answers Anchored in Research Papers.
  See `NOTICE`.
- Local location: `<workdir>\data\qasper\`.

| Split | Papers | Questions |
|---|---|---|
| train | 888 | 2593 |
| validation (dev) | 281 | 1005 |
| test | 416 | 1451 |

Archives and checksums:

- `https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz`
  — SHA-256 `a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a`;
  contains `qasper-train-v0.3.json` and `qasper-dev-v0.3.json`.
- `https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz`
  — SHA-256 `72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72`;
  contains `qasper-test-v0.3.json`.

Fetch: `python scripts/fetch_qasper.py`. It retries each download up to 3
times, verifies the SHA-256 before unpacking, skips an archive already on
disk with a matching checksum, and exits non-zero on any checksum or count
mismatch.

Loader: `docmind_ft.qasper.load_qasper(path)` normalizes one split into
papers with title, abstract, paragraphs (section name plus half-open word
offsets over the document's whitespace-split stream), and questions with
their annotator answers. Test-split questions keep whatever answer list
the file carries; the released test file includes annotator answers, so
Q-TEST stratification uses them.

## F1.2 build (2026-11-15)

- Chunking: vendored P7 `chunk_pages` (150 words, 25 overlap) over
  pseudo-pages (page = 1 + floor(word_offset / 500)). 46,411 chunks from
  1,585 papers; 1,584 papers yield at least one chunk (one paper yields
  none). Mean 29.3 chunks/paper, median 28, min 1, max 209.
- Splits (seed 20261207, at most 3 questions per paper, stratified by
  answer type): Q-DEV 200 questions / 144 papers
  (SHA-256 `82a21e035582d999eb510f37dc6b49ebfbe4de90dd9e5a29ca531b854a259e8c`),
  Q-TEST 400 questions / 271 papers
  (SHA-256 `4d236746a55c55b05f3e8b5318b1a674a6fa3295747541fa5e65f99e8d2d43e3`).
  Mixed-label questions (annotators disagree on answerability): 13 in
  Q-DEV, 51 in Q-TEST; kept for F1, excluded from abstention counts.
- Retrieval is scoped to each question's own paper (see DECISIONS.md):
  top-10 comes from that paper's chunks only. Embeddings: fastembed
  `sentence-transformers/all-MiniLM-L6-v2` (ONNX, 384-dim), exact cosine,
  chunk-id tie-break. Embeddings are cached fingerprint-keyed under
  `<workdir>\data\work\`; the full chunk embedding took 20,216 s
  single-threaded, and the re-run hit the cache (build in 225 s).
- Gold coverage (script section 3.5 step 4): 4,303 of 5,049 questions
  have gold chunks (the rest are unanswerable or gold-less). A gold chunk
  appears in the top-10 for 86.5% overall (3,721 / 4,303): train 82.7%
  (1,738 / 2,101), dev 88.9% (793 / 892), test 90.8% (1,190 / 1,310).
  On the frozen eval samples: Q-DEV 86.4% (153 / 177), Q-TEST 90.6%
  (328 / 362). By answer type: extractive 87.1%, free-form 85.5%,
  yes/no 84.9%. Note: Q-DEV yes/no is 65.0% (13 / 20) on a small
  sample — a watch item, not a gate failure.
- Train composition for F1.4: 2,593 questions — 2,101 answerable with
  gold, 271 unanswerable, 221 answerable without gold (excluded from
  training: they cannot pass the V2 gold-citation check).
- Artifacts under `<workdir>\data\work\`: `chunks.jsonl` (46,411 rows),
  `embeddings.npy` (46,411 x 384), `questions.jsonl` (5,049 rows,
  including `gold_scores`: gold chunk id to real cosine score).

## F1.4 train files (2026-11-20)

Three frozen train files under `data/`, produced from the 2,593 Q-TRAIN
questions (2,101 answerable with gold, 271 unanswerable; 221 answerable
without gold excluded from training).

| File | Rows | Abstention share | I2 valid share |
|---|---|---:|---:|
| `data/train.jsonl` | 1,444 | 0.1891 | 0.9903 |
| `data/train_nodistill.jsonl` | 1,444 | 0.1891 | 1.0000 |
| `data/train_data25.jsonl` | 362 | 0.1796 | 0.9945 |

Each row stores `prompt`, `completion` and `meta` (`question_id`, `paper_id`,
`case`, `answer_type`, `branch`, `canary`). Full per-file I2 error details in
`reports/F1-train-stats.json`.

## F1.5 HOLD set (frozen 2026-11-20)

- 96 items (84 answerable, 12 unanswerable), 4 per paper across 24 post-cutoff
  papers, IDs `h01`-`h96`.
- Location: `evaluation/holdout/holdout_questions.jsonl`.
- Freeze hash (SHA-256): `43b7637e2841b81eef50e8745b7275f2abeadaec5af975c3423e631a5be6a8b3`
  (recorded in `evaluation/gates.json`).
- Retrievability: 68 of the 84 answerable items retrievable in the top-10
  (informational only; unretrievable items are kept).
- Verifier: `scripts/verify_holdout.py` passes 96/96 (exit 0).

## F1.6 PAPER16 and frozen contexts (2026-11-20)

### PAPER16
- 16 questions (`d01`-`d12`, `a01`-`a04`) vendored from Project 7 into
  `evaluation/paper16/questions.py`; web questions (`w01`-`w04`) excluded.
- Source paper: "Attention Is All You Need" (arXiv 1706.03762v7).
- Local copy: `<workdir>\data\paper16\attention.pages.json` (15 pages).
- PDF SHA-256: `bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697`
  (verified against the P7 corpus manifest).

### Frozen retrieval contexts
Four files under `evaluation/contexts/` (chunk texts not stored; re-derived from
paper text at harness run time). Row format:
`{"question_id", "paper_id", "chunks": [{"chunk_id", "score", "page"}, ...]}`,
top-10 per question, own paper only, scores rounded to 6 decimals.

| File | Rows | SHA-256 |
|---|---|---|
| `contexts_qdev.jsonl` | 200 | `1e6a9acecb34900e46d62db27a5e10bb9bc9daf1eb45a14a44b0e7ffe9718ead` |
| `contexts_qtest.jsonl` | 400 | `867228f1d345327cb0d77cfdaafc955b0f9a24bd748895f144d1ea3b61948bac` |
| `contexts_hold.jsonl` | 96 | `4e51514b0b1dabace57b04a3b114eaf6b9abeca95b616f777624bd12377ce044` |
| `contexts_paper16.jsonl` | 16 | `d5ac1fe4a34af4f2478bdcea690d686a7607e7846d77f6c5e10574312be505d1` |

Hashes recorded in `reports/hashes.json`; build is byte-for-byte reproducible
(run twice, identical output).

## F1.7 leakage gate I1 (2026-11-20)

Gate I1 proves the training data cannot leak the evaluation sets. All three
checks pass (`scripts/check_leakage.py`, exit 0; report in
`reports/F1-leakage.md`):

1. **Paper-id overlap**: zero overlap among Q-TRAIN (888 papers), Q-DEV
   (144 papers) and Q-TEST (271 papers).
2. **Title overlap**: zero normalized-title overlap between the 1,585 QASPER
   papers and the 24 HOLD manifest titles or the Transformer paper title
   ("Attention Is All You Need").
3. **13-gram matches**: zero exact 13-gram matches between any train row
   (5,204,916 instances; 1,586,838 distinct) and any HOLD/PAPER16 question,
   gold answer or key fact (195 distinct eval 13-grams).

## F1.3 teacher pilot (2026-11-15)

Teacher: local `qwen3:8b` through Ollama (`think: false`, temperature
0.2, `num_ctx` 4096, `num_predict` 160, fixed seed, one request at a
time). License: Apache-2.0. Input is the student's prompt plus a hint
block after the question: the human reference answer and the supporting
chunk ids. The student never sees the hint.

Verification filter V1-V4 (a teacher answer is kept only if all hold):
V1 format (valid citations only, at most 90 words, no hint wording, no
canary); V2 cites at least one gold chunk; V3 correctness against the
human answer (yes/no same polarity as the first word, otherwise maximum
token-F1 over annotators at least 0.30); V4 not a near-copy (no run of
more than 40 identical consecutive words with any chunk).

Pilot (150 examples): pass rate 0.558 on gold rows; rubric audit of 25
accepted answers found 23 of 25 acceptable (every claim supported by a
cited chunk, cited chunks are the ones that support the claim, answers
the question asked, does not mention a reference answer/hint/expert,
one to three sentences). The pre-registered bar (pass rate at least
0.45 and at least 23 of 25 acceptable) was met, so training uses
distilled targets. Full build: 2,372 prompts, kept 1,444, dropped 928;
failed rules V3 820, V2 72, V1 29, V4 6.

## F4 training data (2026-11-26)

The main run used a max_length filter (filter, never truncate) because
long rows do not fit the 8 GB card for training:

| File | Rows | Dropped | Notes |
|---|---|---|---|
| `data/train_f4_2816.jsonl` | 1,423 | 21 | Tried first; failed 4 times (eval OOM, then training OOM) |
| `data/train_f4_2560.jsonl` | 1,318 | 126 | The file actually trained on; canary passed (6 of 6 steps, peak VRAM 6.72 GB) |

The 2560 set is a subset of `data/train.jsonl` filtered by token length
(measured with the real tokenizer); the training configuration
(`configs/train_main.yaml`) keeps max_length 3072, so I2 keeps all
1,318 rows. The 2816 set's I2 valid share was 1.000 and I3 20 of 20.

## 2560-token cutoff bias (measured 2026-12-01)

The 2560 filter did not drop rows at random. Comparing the 126 dropped
rows with the 1,318 kept rows in the released files
(`scripts/analysis_cutoff_bias.py`):

| Measure | Kept (1,318) | Dropped (126) |
|---|---|---|
| Mean completion words | 35.6 | 40.7 (+14.2%) |
| Extractive share | 50.4% | 55.6% |
| Free-form share | 17.0% | 22.2% |
| Unanswerable share | 19.3% | 12.7% |
| Yes/no share | 13.3% | 9.5% |

Answerable rows were dropped at 9.4% (110 of 1,173) against 5.9%
(16 of 271) for unanswerable rows, and the dropped answers are longer.
The trained model therefore saw proportionally fewer long extractive
and free-form answers than the full set contains. This is consistent
with FT-main's terseness on Q-TEST (mean 24.28 words against B0's
95.47), but it does not by itself prove the cutoff caused the
terseness: the teacher answers are short in both sets. The filter is
also not reproducible from `configs/train_main.yaml` alone
(max_length 3072); the exact trained set is
`data_release/train_f4_2560.jsonl.gz`.

## Teacher-label noise audit (P1, 2026-12-01)

The teacher labels are hint-fed (the teacher saw the human answer),
and the only earlier check was the 25-item F1.3 pilot audit. A second
audit sampled 100 trained items from `data/train_f4_2560.jsonl`
(seed 20261207, excluding the 25 pilot items;
`scripts/teacher_audit_sample.py`). Method: a programmatic screen on
all 100 (citation validity, abstention form, citation-support
overlap, agreement with the human reference), then a close read of
20 answerable items (the 10 screen-flagged plus 10 spot-checks).
Results (`evaluation/results/teacher_audit.json`):

- The screen-plus-spot-check pass found 4 defects. On 2026-12-02
  Hamza delegated his 10 marked reads to Sol, who close-read all
  100 items against the same defect standard (the cited chunk must
  support the claim; partial support counts as a defect). The close
  read found 19 more: **23 defects in 100 items (defect rate 0.230,
  95% Wilson interval 0.158 to 0.322)**. The programmatic screen is
  unreliable for citation support.
- 22 of the 23 defects are unsupported citations on answerable
  items (22 of 79 = 0.278, interval 0.192 to 0.386): the answer is
  correct, but the cited chunk does not contain the evidence —
  mostly chunk-boundary partials and swapped markers. One defect is
  a wrong answer (two correct percentages mapped to the wrong
  comparators). There were 0 wrong abstentions; all 21 sampled
  unanswerable rows carry the canonical abstention sentence.
- Combined with the F1.3 pilot audit (2 defects in 25): 25 defects
  in 125 audited items (interval 0.139 to 0.279).

So the hint-fed teacher's noise sits in citation choice, not in
answer correctness — consistent with FT-main's citation support
(0.643 † on Q-TEST) trailing its citation validity (1.000). The
close read is a second model-side audit, not a human anchor; the
per-item verdicts are in `reports/teacher-audit-100.md`.

## Data release (P0-5, 2026-12-01)

The derived training data is released in `data_release/` under
CC BY 4.0 (QASPER's license, with attribution):

- `train.jsonl.gz` — 1,444 rows, SHA-256
  `973be0bf2c8cae7f27afa2474a7765b803a3cd148639f4bdd5f23f2f903678a3`.
- `train_f4_2560.jsonl.gz` — the 1,318 rows the shipped model trained
  on, SHA-256
  `e50b1ca7e7c18932bbbd0f1593cc722f9561952afd23d963adb04fcd0d3584da`.

`data_release/manifest.json` records raw and gzipped hashes. The
sealed-test evidence is likewise in git: `reports/test-eval-ledger.jsonl`
(11 lines), `reports/hashes.json`, and the raw outputs gzipped under
`evaluation/results/` — 16 of 20; four outputs (b0_hold, b0_paper16,
b1_paper16, r_hold) contain a 25-word span copied from a HOLD/PAPER16
source paper and are recorded by hash only
(`scripts/check_output_spans.py`).
