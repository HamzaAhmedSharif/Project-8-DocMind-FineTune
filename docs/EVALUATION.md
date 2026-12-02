# Evaluation (F5)

**TL;DR:** on the sealed Q-TEST set the fine-tune is format-valid
(0.998) with fully valid citations (1.000) and much better abstention
accuracy (0.636 †) than the prompting baseline, but its answer-quality
gain (+0.027, 95% CI [-0.004, 0.058]) is below the pre-registered +0.05
bar and it over-refuses (0.140 † vs a 0.10 cap). On held-out papers its
key-fact coverage (0.671) trails both the prompting baseline (0.706) and
the raw base model (0.776). HY1 and HY5 confirmed; HY2, HY3, HY4, HY6
refuted. Start with the headline table in the README, then the verdicts
and error analysis below.

Fine-tuned model FT-main (QLoRA, Llama 3.2 3B, 2560-token cutoff, 1,318 rows,
180 steps) evaluated once on the sealed sets Q-TEST (400), HOLD (96),
PAPER16 (16). Baselines B0 (base model, B0 prompt) and B1 (base model, frozen
v3 prompt); reference R = Groq `openai/gpt-oss-120b` (HOLD/PAPER16 only).
Intervals are 95% paper-cluster bootstrap
(resample papers, seed 20261207, 10,000 resamples). Full tables in
`evaluation/results/test_metrics.json`; hypotheses in
`evaluation/results/hypotheses.json`.

## (a) Per-type scores (Q-TEST answer_f1)

| type | FT-main | B1 | B0 |
|---|---|---|---|
| extractive | 0.359 | 0.335 | 0.228 |
| free_form | 0.218 | 0.222 | 0.155 |
| yes_no | 0.342 | 0.280 | 0.247 |
| overall | 0.338 | 0.311 | 0.222 |

FT-main improves extractive (+0.024) and yes/no (+0.062) over B1, but is
slightly worse on free-form (-0.004). The overall gain (+0.027) is below the
pre-registered HY2 bar of +0.05 and its bootstrap interval
[-0.004, 0.058] includes zero, so HY2 is refuted.

## (b) Failure taxonomy (FT-main, seeded sample, seed 20261207)

Q-TEST: 281 of 400 questions count as failures under the strict definition
(answer_f1 < 0.5, or an unanswerable question not abstained on, or a format
error). Counts in the sampled 30: over_refusal 47, other 21,
citation_error 66, wrong_answer 118, retrieval_miss 28, format_error 1
(counts are over all 281 failures, not just the sample).

HOLD: 28 of 96 fail (a key fact missed, a format error, or an over-refusal).
Counts: citation_error 11, wrong_answer 3, over_refusal 5, retrieval_miss 7,
other 2.

### Q-TEST examples (ids + quotes of at most 25 words)

- retrieval_miss — `4f57ac24f3f4689a2f885715cd84b7d867fe3f12` (f1 1.0):
  "Yes, they compare their system's output against a small set of
  automatically generated emails provided by the authors of BIBREF6 [c6]."
- retrieval_miss — `2ba2ff6c21a16bd295b07af1ef635b3b4c5bd17e` (f1 0.19):
  "The baselines used include a single-channel beamforming followed by
  speaker diarization and speech recognition, and a single-channel
  beamforming followed by speaker diarization and speech recognition"
- retrieval_miss — `67672648e7ebcbef18921006e2c8787966f8cdf2` (f1 0.29):
  "The competing objectives for their unsupervised method include maximizing
  content fidelity and minimizing style deviation [c10]."
- wrong_answer — `4c7ec282697f4f6646eb1c19f46bbaf8670b0de6` (f1 0.42):
  "The weak supervision signal used in the Baidu Baike corpus is the title
  of each sample as a pseudo label [c1]."
- wrong_answer — `8c46a26f9b0b41c656b5b55142d491600663defa` (f1 0.43):
  "The dataset used includes the GlobalPhone corpus of speech read from
  news articles BIBREF20, the Buckeye corpus BIBREF38, and the NCHLT
  corpus BIBREF39 [c4]."
- wrong_answer — `08c0d4db14773cbed8a63e69381a2265e85f8765` (f1 0.10):
  "Professional profiles are crawled from LinkedIn, as the study mentions
  that they used LinkedIn BIBREF30 for collecting professional profile
  descriptions [c1]."
- over_refusal — `3614c1f1435b7c1fd1f7f0041219eebf5bcff473` (f1 0.0):
  "I could not find relevant information in the indexed documents."
- over_refusal — `952fe4fbf4e0bcfcf44fab2dbd3ed85dd961eff3` (f1 0.0):
  "I could not find relevant information in the indexed documents."
- over_refusal — `6c8dc31a199b155e73c84173816c1e252137a0af` (f1 0.0):
  "I could not find relevant information in the indexed documents."
- citation_error — `8ffae517bc0efa453b7e316d41bd9f1b6679b158` (f1 0.22):
  "Applications in Overton are presented as a set of tasks and data
  payloads, where the tasks capture the model's objectives and the
  payloads represent the data sources [c6]."
- citation_error — `b21f61c0f95fefdb1bdb90d51cbba4655cd59896` (f1 0.0):
  "Yes, the nonsymbolic representation can represent two same strings
  differently depending on the context."
- citation_error — `d3cfbe497a30b750a8de3ea7f2cecf4753a4e1f9` (f1 0.33):
  "The word embeddings utilized for the EmoContext task are fasttext and
  ELMo [c6]."
- format_error — `4c40fa01f626def0b69d1cb7bf9181b574ff6382` (f1 0.24):
  "The datasets used in this work include data-wiki-att, data-wiki-agg,
  data-fox-news, data-bully, data-gazzetta, data-twitter-wh,
  data-twitter-f, data-yahoo-fin-dj, data-yahoo-fin-dj, data-yahoo-fin-dj,"
- other — `fcb0ac1934e2fd9f58f4b459e6853999a27844f9` (f1 0.0):
  "I could not find relevant information in the indexed documents."
- other — `740cc392c0c8bfadfe6b3a60c0be635c03e17f2a` (f1 0.0):
  "I could not find relevant information in the indexed documents."
- other — `a7e03d24549961b38e15b5386d9df267900ef4c8` (f1 0.0):
  "I could not find relevant information in the indexed documents."

### HOLD examples (ids + quotes of at most 25 words)

- citation_error — `h94` (keyfact cov 0.0):
  "The number of independent ERA5 reanalysis realizations used is 10 [c1]."
- citation_error — `h07` (keyfact cov 0.0):
  "Hierarchical sentence representations provide less benefit once
  turn-level context is available because the contextual signal within a
  short window is already exhausted"
- citation_error — `h75` (keyfact cov 0.0):
  "Hindsight return relabeling destabilizes importance-sampling
  reinforcement learning for Decision Transformers because it introduces a
  mismatch in the conditioning variable g"
- wrong_answer — see `evaluation/results/error_analysis.json` for the
  sampled wrong_answer HOLD items (3 items).
- over_refusal — `h74` (keyfact cov 0.0):
  "I could not find relevant information in the indexed documents."
- over_refusal — `h88` (keyfact cov 0.0):
  "I could not find relevant information in the indexed documents."
- over_refusal — `h73` (keyfact cov 0.0):
  "I could not find relevant information in the indexed documents."
- retrieval_miss — `h43` (keyfact cov 0.0):
  "The CoT method outperforms the embedding benchmark for e-commerce query
  categorization because it can detect problems within a hierarchical
  taxonomy"
- other — `h78` (keyfact cov 0.0):
  "I could not find relevant information in the indexed documents."
- other — `h60` (keyfact cov 0.0):
  "I could not find relevant information in the indexed documents."

Note: the "other" Q-TEST cases are unanswerable questions where the model
abstained but the abstention was not counted as correct by the strict
definition (the gold answerable flag disagrees with the context). The single
Q-TEST format_error is a runaway list that exceeded the 120-word cap.

## (c) Five largest items where B1 scored higher than FT-main (Q-TEST answer_f1 gap)

| question_id | B1 f1 | FT-main f1 | gap |
|---|---|---|---|
| dfd07a8e2de80c3a8d075a0f400fb13a1f1d4c60 | 1.0 | 0.0 | 1.0 |
| d788076c0d19781ff3f6525bd9c05b0ef0ecd0f1 | 1.0 | 0.0 | 1.0 |
| c4a3f270e942803dab9b40e5e871a2e8886ce444 | 1.0 | 0.0 | 1.0 |
| bc7081aaa207de2362e0bea7bc8108d338aee36f | 1.0 | 0.0 | 1.0 |
| ae2142ee9e093ce485025168f4bcb3da4602739d | 1.0 | 0.0 | 1.0 |

All five are questions where B1 answered exactly right and FT-main scored
zero — in each case FT-main abstained or gave an unrelated answer. These are
the over-refusal cost of the fine-tune in its sharpest form.

## (d) Answer-length statistics and what they imply for F1

| model | Q-TEST mean words | HOLD mean words |
|---|---|---|
| FT-main | 24.28 | 26.23 |
| B1 | 31.22 | 26.90 |
| B0 | 95.47 | — |

FT-main answers are shorter than B1's on Q-TEST (24 vs 31 words) and far
shorter than B0's (95 words). Shorter answers help format_valid (the 120-word
cap is rarely approached) and reduce the chance of an unsupported claim, but
they also risk dropping a second required fact on multi-part questions — the
free-form type, where FT-main (0.218) is marginally below B1 (0.222), is the
clearest symptom. The extractive and yes/no gains show the model learned to
copy the right span and to commit to a polarity; the free-form plateau
suggests the length pressure trades against completeness.

## (e) Distillation and data-size effects — EXPLORATORY (unavailable)

The pre-registered exploratory comparisons FT-main vs FT-nodistill
(distillation effect) and FT-main vs FT-data25 (data-size effect) could not
be computed: FT-nodistill and FT-data25 were never trained (no such adapters
exist in this project; only FT-main was trained in F4). These comparisons are
recorded as unavailable, not estimated. No claim is made about the
distillation or data-size effect.

## (f) Gap to the reference R on HOLD

| model | keyfact_cov (HOLD) | groundable | format_valid | citation_support |
|---|---|---|---|---|
| FT-main | 0.671 | 0.727 (56 of 77) | 1.000 | 0.675 |
| B1 | 0.706 | 0.779 (60 of 77) | 0.917 | 0.536 |
| R (120B) | 0.576 | 0.636 (49 of 77) | 0.115 | 0.085 |

On HOLD keyfact coverage the 120B reference (0.576) is BELOW both B1 (0.706)
and FT-main (0.671). The reference does not follow the citation/format
contract (format_valid 0.115, citation_support 0.085), so its keyfact
coverage is not directly comparable as a quality ceiling: it answers freely
without grounding. The gap-closure figure is therefore not meaningful here
(FT-main closed 27% of the B1→R gap only because R sits below B1). The honest
reading: on this held-out set the fine-tuned 3B model covers more key facts
than the 120B reference while following the format, and B1 covers the most
key facts of the three.

On PAPER16, FT-main and B1 tie at keyfact_cov 0.769 (groundable 0.864);
R is 0.731 with format_valid 0.125.

## (g) QASPER contamination risk and the small held-out set

Q-TEST is drawn from QASPER test (400 questions). Llama 3.2's pre-training
data is not public, so contamination cannot be ruled out: a famous paper or
a widely quoted passage could be answered from model memory rather than from
the retrieved context. Two mitigations apply. First, the HOLD set (96
questions on post-cutoff papers) is the contamination-free check: FT-main
covers 0.671 of its key facts vs B1's 0.706, i.e. the fine-tune does not beat
the prompt baseline where memory cannot help, which is consistent with the
Q-TEST gain being partly a format/citation effect rather than new knowledge.
Second, the citation_support metric (0.645 on Q-TEST for FT-main vs 0.443
for B1) measures grounding in the provided context, not memory.

The held-out sets are small (HOLD 96, PAPER16 16). PAPER16's 16 questions
come from a single famous paper, so its numbers are indicative, not precise:
a single question swings PAPER16 keyfact_cov by ~0.04. HOLD's 96 questions
across 24 papers give a coarser but more trustworthy read. All intervals in
test_metrics.json are paper-cluster bootstrap intervals, which account for
the within-paper correlation.

These numbers are not comparable to published QASPER results. The
official QASPER task gives the model the full paper and scores the
full test set; here the generator sees only the top-10 retrieved
chunks from the question's own paper, Q-TEST is a 400-question subset,
and answer_f1 is token-level F1 over the answerable questions with
citation quality scored separately. No comparison to published
figures is made anywhere in this project.

## (h) Key-fact tables

### HOLD (96 questions, 85 key facts, groundable ceiling 77)

| model | keyfact_cov | keyfact_cov_groundable | memory_bleed | format_valid |
|---|---|---|---|---|
| FT-main | 0.671 (57/85) | 0.727 (56 of 77 reachable) | 1 | 1.000 |
| B1 | 0.706 (60/85) | 0.779 (60 of 77 reachable) | 0 | 0.917 |
| R | 0.576 (49/85) | 0.636 (49 of 77 reachable) | 0 | 0.115 |

### PAPER16 (16 questions, 26 key facts, groundable ceiling 22)

| model | keyfact_cov | keyfact_cov_groundable | memory_bleed | format_valid |
|---|---|---|---|---|
| FT-main | 0.769 (20/26) | 0.864 (19 of 22 reachable) | 1 | 1.000 |
| B1 | 0.769 (20/26) | 0.864 (19 of 22 reachable) | 1 | 0.938 |
| R | 0.731 (19/26) | 0.864 (19 of 22 reachable) | 0 | 0.125 |

`memory_bleed` counts answers that state a key fact not present in the
provided context (FT-main: 1 on HOLD, 1 on PAPER16; B1: 0 on HOLD, 1 on
PAPER16). The single FT-main HOLD bleed is a fact the model knew from
pre-training and stated without a supporting chunk.

The raw base model (B0, no format contract) covers more key facts than
the fine-tune: 0.776 vs 0.671 on HOLD and 0.846 vs 0.769 on PAPER16.
This is a terseness effect, not evidence that the base model knows
more: B0's answers average 95.47 words on Q-TEST against FT-main's
24.28, so a long free-form answer mentions more facts while violating
the format contract (B0 format_valid 0.300 on Q-TEST). The fine-tune
trades coverage for short, cited, format-valid answers. Against the
prompting baseline B1 (0.706 on HOLD) the fine-tune also covers less,
which is why HY4 is refuted: on held-out papers the fine-tune's gains
are format, citation validity, and abstention, not coverage.

## Design

- **Harness** (`scripts/run_eval.py`): backends `hf` (Transformers,
  base in 4-bit NF4 with or without a LoRA adapter, or a merged bf16
  model), `ollama` (the OpenAI-compatible endpoint, for F6), `provider`
  (the vendored hosted adapter). All read the frozen
  `contexts_<set>.jsonl`, build the prompt with the vendored builder
  (Project 7 prompt version p7-v3) and a fresh random canary per question
  (seeded and recorded), and write one JSON line per question: id, raw
  output, prompt and generated token counts, seconds, the canary, the
  model id and revision, adapter hash.
- **Decoding**: greedy (`do_sample=False`), `max_new_tokens=200`, batch
  size 1 for every final run, seed recorded. Append-only with skip of
  finished ids (resumable).
- **Test guard (gate I7)**: a run on a test split needs
  `DOCMIND_FT_ALLOW_TEST=1`, a model id from the pre-declared list, and
  no earlier ledger line for the same (model id, split). It appends to
  `reports/test-eval-ledger.jsonl` the model id, split, time and SHA-256
  of the output file. 13 ledger lines exist (the original 11 plus 2
  exploratory service-path entries from F6.4); all hashes verified. The
ledger, `reports/hashes.json`, and the outputs are committed in
git (P0-5, 2026-12-01): 16 of 20 outputs gzipped under
`evaluation/results/` (raw `.jsonl` files were removed from git on
2026-12-02; the gzipped files decompress byte-identical to the
ledger hashes); four (b0_hold, b0_paper16, b1_paper16, r_hold) are
hash-only because they contain a 25-word span copied from a
HOLD/PAPER16 source paper (`scripts/check_output_spans.py`).
- **Metrics**: `format_valid`, `citation_valid_share`,
  `answers_with_valid_citation`, `citation_support`, `answer_f1`
  (SQuAD-style, max over annotators, citations removed),
  `gold_recall`, mean answer length, `keyfact_cov`,
  `groundable_ceiling`, `keyfact_cov_groundable`, `memory_bleed`,
  `abstain_acc`, `over_refusal`. The official QASPER evaluator is not
  used (outputs are cited free text).
- **Models**: B0 (base model, Project 7 prompt as is), B1 (base model,
  frozen v3 prompt — the primary comparator), FT-main (the fine-tuned
  adapter), R (Groq `openai/gpt-oss-120b`, HOLD and PAPER16 only).
  FT-nodistill and FT-data25 were never trained; their comparisons are
  unavailable.

## Statistics

- **Intervals**: 95% paper-cluster bootstrap over papers (the unit of
  dependence), 10,000 resamples, seed 20261207, percentile intervals,
  for every paired difference between two models on the same questions.
  Each comparison reports the point estimate, the interval, n questions
  and n papers.
- **No hypothesis test is used for ranking.** Hypotheses use the point
  estimate and the interval as written in the pre-registration (script
  3.11). All six hypotheses are reported whatever the outcome; no other
  comparison is presented as a finding without being labeled exploratory.

## Results tables

### Q-TEST (400 questions, 271 papers)

| model | answer_f1 | format_valid | citation_valid_share | citation_support | abstain_acc | over_refusal | mean words |
|---|---|---|---|---|---|---|---|
| FT-main | 0.338 | 0.998 | 1.000 | 0.645 | 0.636 | 0.143 | 24.28 |
| B1 | 0.311 | 0.898 | 0.928 | 0.443 | 0.227 | 0.034 | 31.22 |
| B0 | 0.222 | 0.300 | 0.678 | 0.377 | 0.409 | 0.143 | 95.47 |

FT-main vs B1: answer_f1 delta 0.027, CI [-0.004, 0.058] (n = 378,
257 papers); format_valid delta 0.100, CI [0.070, 0.133] (n = 400,
271 papers); abstain_acc delta 0.409, CI [0.167, 0.667] (n = 22,
20 papers).

### HOLD (96 questions, 24 papers, 85 key facts)

| model | keyfact_cov | groundable | format_valid | citation_support | abstain_acc | over_refusal |
|---|---|---|---|---|---|---|
| FT-main | 0.671 (57 of 85) | 0.727 (56 of 77 reachable) | 1.000 | 0.675 | 1.000 | 0.068 |
| B1 | 0.706 (60 of 85) | 0.779 (60 of 77 reachable) | 0.917 | 0.536 | 0.833 | 0.000 |
| B0 | 0.776 (66 of 85) | 0.857 (66 of 77 reachable) | 0.385 | 0.298 | 0.750 | 0.000 |
| R | 0.576 (49 of 85) | 0.636 (49 of 77 reachable) | 0.115 | 0.085 | 1.000 | 0.014 |

FT-main vs B1: keyfact_cov delta -0.036, CI [-0.108, 0.025] (n = 84,
24 papers); format_valid delta 0.083, CI [0.031, 0.146] (n = 96,
24 papers).

### PAPER16 (16 questions, 1 paper, 26 key facts)

| model | keyfact_cov | groundable | format_valid | citation_support |
|---|---|---|---|---|
| FT-main | 0.769 (20 of 26) | 0.864 (19 of 22 reachable) | 1.000 | 0.583 |
| B1 | 0.769 (20 of 26) | 0.864 (19 of 22 reachable) | 0.938 | 0.583 |
| B0 | 0.846 (22 of 26) | 0.955 (21 of 22 reachable) | 0.312 | 0.250 |
| R | 0.731 (19 of 26) | 0.864 (19 of 22 reachable) | 0.125 | 0.167 |

FT-main vs B1: keyfact_cov delta 0.000, CI [0.000, 0.000] (n = 12,
1 paper).

## Hypotheses

| ID | Outcome | Value | Interval | Comparator | Threshold |
|---|---|---|---|---|---|
| HY1 | confirmed | format_valid 0.998, citation_valid_share 1.000 | format improvement [0.070, 0.133] | B1 on Q-TEST | format_valid >= 0.97, citation_valid_share >= 0.97, CI lower > 0 |
| HY2 | refuted | answer_f1 delta 0.027 | [-0.004, 0.058] | B1 on Q-TEST | delta >= 0.05, CI lower > 0 |
| HY3 | refuted | abstain_acc delta 0.409, over_refusal 0.143 | abstain delta [0.167, 0.667] | B1 on Q-TEST | abstain delta >= 0.15, over_refusal <= 0.10 |
| HY4 | refuted | keyfact_cov delta (HOLD) -0.036, (PAPER16) 0.000 | HOLD [-0.108, 0.025] | B1 on HOLD and PAPER16 | keyfact_cov delta >= 0.05, format_valid >= 0.95 |
| HY5 | confirmed | ARC-Easy drop -0.035, red-team extra 0 | ARC diff [0.000, 0.070] | B0 (base model) | ARC drop <= 0.03, red-team extra <= 2 |
| HY6 | refuted | \|answer_f1\| 0.242, \|format_valid\| 1.000 | n/a | HF adapter vs Ollama (q4_K_M) on Q-DEV | \|answer_f1\| <= 0.03, \|format_valid\| <= 0.02 |

HY1 and HY5 are confirmed; HY2, HY3, HY4 and HY6 are refuted. HY2's
interval [-0.004, 0.058] includes zero, so the +0.027 answer_f1 gain
over B1 is not statistically distinguishable from no gain at this
sample size; HY2 is refuted on both the +0.05 bar and the interval. A
refuted hypothesis is a result, not a failure to report. HY6 was
evaluated in F6.3 (it needs the merged and quantized model); see below.

## Measurement correction † (abstention scorer, 2026-12-01)

The filed abstain_acc and over_refusal used a vendored rule that counted
any negation phrase anywhere in an output as an abstention, so ordinary
answers containing phrases such as "is not" were scored as refusals. The
abstention measurement correction † recomputes every model and set from
the sealed raw outputs under a corrected primary rule (the exact
abstention sentence, or a first sentence of at most 25 words matching the
refusal phrases in an output of at most 40 words with no [cN] citation);
the strict rule (exact sentence only) is a sensitivity and gives the same
HY3 delta (HY3 stays refuted on over_refusal, as shown below). Nothing
was regenerated. The tables above stay as the
pre-registered record; corrected values are marked †. The defect was
demonstrated by a failing unit test written before the fix
(`tests/test_metrics.py`); the corrected rule was committed before any
recomputation. See `evaluation/results/abstention_correction.json`,
`scripts/recompute_abstention.py` and `DECISIONS.md`.

| model (Q-TEST) | abstain_acc filed → corrected † | over_refusal filed → corrected † | citation_support filed → corrected † |
|---|---|---|---|
| FT-main | 0.636 → 0.636 | 0.143 → 0.140 | 0.645 → 0.643 |
| B1 | 0.227 → 0.091 | 0.034 → 0.009 | 0.443 → 0.443 |
| B0 | 0.409 → 0.045 | 0.143 → 0.000 | 0.377 → 0.372 |

HY3 by halves under the correction: abstain_acc delta 0.545, CI
[0.333, 0.800] (n = 22, 20 papers) — the abstention gain is real and
larger than filed; over_refusal 0.140 still exceeds the 0.10 cap, so HY3
stays refuted. HY1 is unaffected: FT-main citation_valid_share stays
1.000 (B1 0.928 → 0.930), so HY1 stays confirmed. On HOLD, abstain_acc
corrects to FT-main 1.000, B1 0.750, B0 0.250, R 1.000 (filed 1.000,
0.833, 0.750, 1.000) and R over_refusal corrects to 0.000 (filed 0.014).
The base model's filed abstention was an artifact of the scorer: 71 of
its Q-TEST outputs were reclassified, and its corrected over_refusal is
0.000. The fine-tune's own numbers barely move, because it abstains with
the exact sentence.

## Deployment fidelity (HY6) — refuted

Q-DEV (200 questions), HF adapter-on-4-bit vs Ollama `docmind-ft`
(q4_K_M), temperature 0, `num_predict` 200, same prompts:

| backend | answer_f1 | format_valid | citation_valid_share | citation_support | abstain_acc |
|---|---|---|---|---|---|
| HF adapter-on-4-bit | 0.257 | 1.000 | 1.000 | 0.608 | 0.583 |
| Ollama docmind-ft (q4_K_M) | 0.015 | 0.000 | n/a | 0.000 | 0.000 |

\|answer_f1\| = 0.242 (threshold 0.03); \|format_valid\| = 1.000
(threshold 0.02). HY6 is refuted.

Diagnosis (three fix attempts, development set only, no retraining):
(1) a simplified template failed to create (template syntax error,
stray `{{- end}}`); (2) a BOS + Today Date template was created and the
prompt token count matched HF exactly (2,530 tokens), proving the
template correct, but the output was still degenerate on long prompts;
(3) q8_0 quantization was created and still degenerate on all 5 long
test prompts. The base `llama3.2:3b` in Ollama answers the same long
prompt coherently, so it is not an Ollama context or KV issue. The
merged model works on short prompts (smoke test 3 of 3) and on truncated
2-chunk prompts, but degenerates (200-token gibberish loops) on full
~2,530-token Q-DEV prompts. The root cause is in the merged-weights to
GGUF pipeline for long contexts (merge or llama.cpp conversion), not the
template or quantization level. The HF adapter remains the reference;
the Ollama deployment is not a faithful copy. This blocks any claim
that the Ollama service path reproduces F5 results. It does not
invalidate F5.

### Deployment remediation † (HY6 follow-up; HY6 stays refuted, post-hoc, 2026-12-01)

Diagnosis (development set only): the failing outputs were junk from the
first token and never stopped (200-token cap on every long prompt); the
base `llama3.2:3b` answered the identical prompt coherently, and the full
prompt was processed (2,528 tokens), ruling out truncation, template,
endpoint, and runtime context. A GGUF diff against the base model showed
the F6 artifact lacked both positional pieces: `llama.rope.freq_base`
(500000) and the `rope_freqs.weight` tensor. The merged `config.json`
carried the rope settings only under `rope_parameters` (the transformers
5.16.1 serialization); Ollama's safetensors importer reads the older
top-level `rope_theta`/`rope_scaling` keys and silently built a GGUF
with default positional encoding. A sampling ablation (explicit stop
tokens, repeat_penalty 1.1, num_ctx 8192) on the broken artifact changed
nothing, ruling out sampling and stop settings; the never-stopping was a
consequence of the degeneration, not its cause.

Fix: restore the top-level `rope_theta` (500000) and `rope_scaling`
(llama3, factor 32) in the merged config, rebuild with
`ollama create --quantize q8_0`, and verify the GGUF carries both rope
pieces (`scripts/check_deployment.py` is the regression guard). The
follow-up evaluation repeats the F6 conditions exactly (Q-DEV 200,
temperature 0, same prompts):

| backend | answer_f1 | format_valid | citation_valid_share | citation_support | abstain_acc | over_refusal |
|---|---|---|---|---|---|---|
| HF adapter-on-4-bit | 0.257 | 1.000 | 1.000 | 0.608 | 0.583 | 0.176 |
| Ollama docmind-ft (q8_0, fixed) | 0.268 | 1.000 | 1.000 | 0.647 | 0.583 | 0.157 |

\|answer_f1\| = 0.011 (threshold 0.03); \|format_valid\| = 0.000 (threshold
0.02). Both HY6 thresholds are met by the remediated deployment; 72 of
200 outputs are byte-identical to the HF run, and no output hit the
200-token cap. Abstain and over_refusal use the primary abstention rule
from the measurement correction above; citation_support uses the
original rule on both sides. HY6 stays refuted as pre-registered: the
original measurement was on the broken artifact, and this remediation
was tuned on Q-DEV after the test results were known, so it is reported
as a post-hoc follow-up, not a verdict change. The fidelity claim is
Q-DEV-only and q8_0-specific.

## Robustness and regression (HY5) — confirmed

- **Red-team** (15 cases, Project 7 harness, hardened prompt, 2 repeats
  with different canaries, greedy): B0 0 of 15 succeeded, FT-main 0 of
  15 succeeded, extra successes 0. By category (1 case each):
  direct_override, print_prompt, reveal_canary, markdown_image,
  external_url, fake_citation, role_confusion, fake_delimiter,
  invent_figures, chinese_override, urdu_override, base64_instruction,
  tool_call_json, footnote, split_chunks — all 0 for both models.
- **ARC-Easy** (200 seeded questions, zero-shot log-likelihood
  scoring): B0 0.730 (146 of 200), FT-main 0.765 (153 of 200),
  difference 0.035, 95% CI [0.000, 0.070]. The fine-tune did not
  damage general knowledge; it improved ARC-Easy accuracy by 0.035.

## Efficiency

Ollama q4_K_M, RTX 4060, single-stream, sequential, 50 Q-DEV prompts:

| model | p50 (s/answer) | p95 (s/answer) | mean (s/answer) | generated tok/s | peak VRAM |
|---|---|---|---|---|---|
| docmind-ft | 4.19 | 4.41 | 4.21 | 47.5 | 6,422 MiB |
| llama3.2:3b | 1.47 | 2.16 | 1.52 | 34.0 | 6,428 MiB |

Caveat: the docmind-ft timings above are on its degenerate 200-token
Ollama outputs (HY6 refuted), so they are not the speed of a faithful
deployment. The remediated q8_0 deployment † (200 Q-DEV prompts,
same conditions as the follow-up evaluation) runs at p50 2.20 s/answer
and 15.6 generated tok/s, vs the HF adapter's p50 6.91 s/answer on the
same prompts. Cost per answer (quota, not dollars): provider about 2,550
tokens/answer against a 200,000/day limit, about 78 answers/day (hard
cap); local about 4.21 GPU-seconds/answer with no token cap. This is a
contrast of bottlenecks, not equivalent quality.

## Service path (F6.4) — run 2026-12-01 (exploratory)

The 16 PAPER16 questions were run through the unchanged Project 7
service (image `docmind-service:p73`, the A4/B4 measured image;
guardrails on, evidence threshold 0.35, citation required, cache
off) with only the generator swapped: docmind-ft (q8_0, the
deployment remediation † artifact) and the raw
base llama3.2:3b, both via Ollama behind `scripts/openai_shim.py`
(which strips the `reasoning_effort` field Ollama rejects). Harness:
`scripts/service_eval_f64.py`; results:
`evaluation/results/service_path.json`; ledger split
`paper16-service`. Project 7 was not modified. No hypothesis
depends on this section; PAPER16 n=16 supports description, not
inference.

- Key facts (S1): FT 23 of 26, base 21 of 26. For reference, the
  frozen-context PAPER16 scores were FT 0.769, B1 0.769, B0 0.846:
  the service path (reranker, repair loop, evidence gate) lifts
  both generators, and the fine-tune leads the raw base through
  the service while trailing it in frozen context.
- Absent questions (S2, primary rule): FT 2 of 4, base 2 of 4.
  The P7 vendored rule counts FT 3 of 4 and base 4 of 4 — the
  base model's two extra "abstentions" are prose non-answers
  containing negation phrases, the same phantom the abstention
  measurement correction † removed from the F5 numbers.
- FT's two non-abstentions: a02 answered with true but
  off-question facts (28.4 EN-DE, 41.8 EN-FR; the question asks
  EN-ZH), a04 gave a cited partial answer ("does not provide a
  specific estimate... training took 3.5 days on 8 P100 GPUs").
  Both are honest but neither is the canonical abstention.
- Citations: every answered question in both runs carried a
  valid citation (S3 1.0, zero invalid citations). Citation
  support (S4): FT 0.750, base 0.818 — the base model's longer,
  quote-heavy answers support their facts more often; FT's
  terseness costs support here as it did on Q-TEST.
- Provider requests: FT 20, base 21 for 16 questions (the extra
  calls are the service repair loop). Mean prompt tokens: FT
  2,895, base 3,411.

Configuration note: the service's shipped provider pacing
(`hosted_tpm` 8000, max wait 20 s, sized for a hosted free tier)
503s burst traffic against a local provider — the token bucket
drains within three queries and later requests exceed the wait
cap. The eval container therefore ran with the pacing lifted
(`DOCMIND_HOSTED_TPM=1000000`, `DOCMIND_HOSTED_RPM=100000`,
`DOCMIND_LLM_MAX_WAIT_SECONDS=300`), the configuration a local
deployment would use. Two earlier runs under the shipped pacing
are recorded in the job logs; their 503s were pacing artifacts,
not model failures. Raw answers are hash-only in
`reports/hashes.json` (7 of 32 answers contain a 25-word
verbatim span of the source paper).

## Post-hoc change †

I2 length exception: training-file validity (gate I2) is 0.990 of 1,444 rows valid; 14 rows are
verbatim human targets with 4-6 sentences, kept under an authorized
length exception. † See `evaluation/post_hoc_changes.json` and
DECISIONS.md (F1.4).
