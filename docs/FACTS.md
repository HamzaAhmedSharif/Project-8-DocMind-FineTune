# Facts

Every number stated in the README and the docs appears here, with its
definition, conditions, source file, commit and date. If a number is not
in this file, it must not appear in the README or the docs (gate I6,
`scripts/check_claims.py`). Values are rounded to 3 decimals unless a
count ("k of n") or a percentage is shown; the full-precision values are
in the source JSON files.

## Headline facts

| Fact | Value |
|---|---|
| FT-main answer_f1 (Q-TEST) | 0.338 |
| FT-main format_valid (Q-TEST) | 0.998 |
| FT-main citation_valid_share (Q-TEST) | 1.000 |
| FT-main abstain_acc † (Q-TEST) | 0.636 |
| FT-main over_refusal † (Q-TEST) | 0.140 |
| FT-main keyfact_cov (HOLD) | 0.671 |
| Hypotheses | HY1, HY5 confirmed; HY2, HY3, HY4, HY6 refuted |
| Training | 180 steps, 1,318 rows, seed 20261207 |
| Unit tests (current) | 309 passed |

The full ledger follows. Every value above also appears as a dated row
below with its source.

Post-hoc change: the I2 length exception (†). 14 rows of `data/train.jsonl`
are verbatim human targets with 4-6 sentences, kept under an authorized
length exception. The file still passes the I2 threshold (0.9903 of 1,444
rows valid, >= 0.99). See `evaluation/post_hoc_changes.json` and
DECISIONS.md (F1.4). †

## Model and training

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| Base model | meta-llama/Llama-3.2-3B-Instruct | The only base model used for baselines, training and evaluation | `evaluation/gates.json` (meta.model_revision) | 00fd147 | 2026-11-24 |
| Base revision | 0cb88a4f764b7a12671c53f0838cd831a0843b95 | Hugging Face revision hash of the base snapshot | `runs/ft-main/model_metadata.json` | 4ba03f0 | 2026-11-26 |
| Seed | 20261207 | Single seed for splits, sampling, bootstrap and training | `evaluation/gates.json`, `configs/train_main.yaml` | 00fd147 | 2026-11-24 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | LoRA on q,k,v,o,gate,up,down; bias none; task CAUSAL_LM | `configs/train_main.yaml`, `runs/ft-main/model_metadata.json` | 4ba03f0 | 2026-11-26 |
| Learning rate | 0.0002 | Cosine schedule, warmup ratio 0.03 (warmup_steps 5) | `configs/train_main.yaml` | 4ba03f0 | 2026-11-26 |
| Training rows (train.jsonl) | 1,444 | Distilled QASPER examples: 1,173 case A + 271 case U | `reports/F1-train-stats.json` | 1061dea | 2026-11-20 |
| Training rows by type | extractive 734, free_form 252, yes_no 187, unanswerable 271 | Counts in `data/train.jsonl` | `reports/F1-train-stats.json` | 1061dea | 2026-11-20 |
| Teacher pass rate (gold) | 0.558 | Share of 2,098 gold-branch teacher rows passing V1-V4 | `reports/F1-train-stats.json` | 1061dea | 2026-11-20 |
| Teacher audit | 23 of 25 acceptable | Rubric audit of 25 accepted teacher answers; all five rubric items held for 23 | `reports/F1-pilot-audit.md` | 1061dea | 2026-11-20 |
| Teacher rows | 2,372 prompts, 2,101 answerable with gold, 271 unanswerable; kept 1,444, dropped 928 | Local qwen3:8b teacher, verified against human answers | `reports/F1-train-stats.json` | 1061dea | 2026-11-20 |
| Abstention share (train.jsonl) | 0.189 (exact 0.1891) | Share of training rows whose target is the abstention sentence | `reports/F1-train-stats.json` | 1061dea | 2026-11-20 |
| Abstention share (train_data25) | 0.180 (exact 0.1796) | Share of data25 rows whose target is the abstention sentence | `reports/F1-train-stats.json` | 1061dea | 2026-11-20 |
| I2 valid share (train.jsonl) | 0.990 (exact 0.9903) | 1,430 of 1,444 rows valid; 14 rows are the I2 length exception † | `reports/F1-train-stats.json` | 1061dea | 2026-11-20 |
| I2 valid share (train_nodistill) | 1.000 | 1,444 of 1,444 rows valid | `reports/F1-train-stats.json` | 1061dea | 2026-11-20 |
| I2 valid share (train_data25) | 0.994 (exact 0.9945) | 360 of 362 rows valid | `reports/F1-train-stats.json` | 1061dea | 2026-11-20 |
| F4 data cutoff | 2560 tokens | Max token length filter (filter, never truncate); 1,318 rows kept, 126 dropped | `data/train_f4_2560.jsonl` | c37cd32 | 2026-11-27 |
| F4 first cutoff tried | 2816 tokens | 1,423 rows kept, 21 dropped; abandoned after 4 failed attempts (eval OOM, then training OOM) | `data/train_f4_2816.jsonl` | 63aae13 | 2026-11-26 |
| F4 steps | 180 of 180 steps completed | 2 epochs over 1,318 rows at GA 16 (166 steps would be 2 epochs; 180 is the cap) | `runs/ft-main/train_loss.csv` | 4ba03f0 | 2026-11-26 |
| F4 canary (2560) | 6 of 6 steps, peak VRAM 6.72 GB | Canary on the 10 longest rows of the 2560 set; passed, no OOM, no spill | `runs/ft-canary-2560/train_loss.csv` | c37cd32 | 2026-11-26 |
| F4 canary (2816) | 6 of 6 steps, peak VRAM 7.29 GB | Canary on the 10 longest rows of the 2816 set; passed, no OOM, no spill | `runs/ft-canary-2816/train_loss.csv` | 63aae13 | 2026-11-26 |
| train_data25 | 362 rows (25% of train.jsonl) | Random 25% sample of train.jsonl; the model was never trained on it (ablation cut) | `data/train_data25.jsonl` | 1061dea | 2026-11-20 |
| F4 final train loss | 0.299 | Train loss at step 180 (first loss 1.043) | `runs/ft-main/train_loss.csv` | 4ba03f0 | 2026-11-26 |
| F4 wall time | 4.88 hours | 19:13 to 00:06 (4h 52m 50s), 180 steps | `reports/logs/f4-main.done` | 4ba03f0 | 2026-11-26 |
| F4 peak VRAM | 6.77 GB | Peak GPU memory during the main run (TH4 threshold 7.6 GB) | `runs/ft-main/model_metadata.json` | 4ba03f0 | 2026-11-26 |
| Adapter size | 48,680,136 bytes | BF16 LoRA adapter (`runs/ft-main/adapter_model.safetensors`) | `runs/ft-main/adapter_model.safetensors` | 4ba03f0 | 2026-11-26 |
| Merged model size | 6,425,529,112 bytes | bf16 merged weights (`B:\p8\models\docmind-ft-merged\model.safetensors`) | `B:\p8\models\docmind-ft-merged\model.safetensors` | 1510533 | 2026-11-27 |
| Merged model SHA-256 | a5cb4fa5cc70d9d5fab48cfefd0b842732abe83f2d5b17b67e76c9ee8fa422a9 | SHA-256 of the merged safetensors file | DECISIONS.md (F6) | 1510533 | 2026-11-27 |
| Merge wall time | 46 s | Time to load the base bf16 on CPU, merge the adapter and save | DECISIONS.md (F6) | 1510533 | 2026-11-27 |
| TH1 loss ratio | 0.463 | Mean train loss over the last 10% of steps divided by the mean over the first 5%; threshold <= 0.70 | `runs/ft-main/train_loss.csv` | 4ba03f0 | 2026-11-26 |
| F4 first-5% mean train loss | 0.905 | Mean train loss over the first 5% of steps (steps 1-9) | `runs/ft-main/train_loss.csv` | 4ba03f0 | 2026-11-26 |
| F4 last-10% mean train loss | 0.419 | Mean train loss over the last 10% of steps (steps 163-180) | `runs/ft-main/train_loss.csv` | 4ba03f0 | 2026-11-26 |
| TH2 dev-loss delta | not measured | Dev-loss evaluation was disabled in F4 to fit the 8 GB card (eval_on_start false, --no-final-eval); no dev-loss curve exists for the main run | DECISIONS.md (F4) | 4ba03f0 | 2026-11-26 |
| TH3 NaN count | 0 | No NaN or infinity in the 180-step train loss | `runs/ft-main/train_loss.csv` | 4ba03f0 | 2026-11-26 |
| TH4 peak VRAM | 6.77 GB | Threshold <= 7.6 GB | `runs/ft-main/model_metadata.json` | 4ba03f0 | 2026-11-26 |

## Data

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| QASPER train | 888 papers, 2,593 questions | QASPER v0.3 train split | `docs/DATA.md` | 1061dea | 2026-11-20 |
| QASPER validation | 281 papers, 1,005 questions | QASPER v0.3 validation split | `docs/DATA.md` | 1061dea | 2026-11-20 |
| QASPER test | 416 papers, 1,451 questions | QASPER v0.3 test split | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Chunks | 46,411 | 150-word windows, 25 overlap, from 1,585 papers | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Gold in top-10 (overall) | 86.5% (3,721 of 4,303) | Share of answerable questions with gold whose gold chunk is in the retrieved top-10 | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Gold in top-10 (train) | 82.7% (1,738 of 2,101) | Same, Q-TRAIN questions | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Gold in top-10 (dev) | 88.9% (793 of 892) | Same, Q-DEV pool questions | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Gold in top-10 (test) | 90.8% (1,190 of 1,310) | Same, Q-TEST pool questions | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Gold in top-10 (Q-DEV) | 86.4% (153 of 177) | Same, frozen Q-DEV sample (177 answerable with gold) | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Gold in top-10 (Q-TEST) | 90.6% (328 of 362) | Same, frozen Q-TEST sample (362 answerable with gold) | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Gold in top-10 by type | extractive 87.1%, free-form 85.5%, yes/no 84.9% | Same, by answer type | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Gold in top-10 (Q-DEV yes/no) | 65.0% (13 of 20) | Small sample; a watch item, not a gate failure | `docs/DATA.md` | 1061dea | 2026-11-20 |
| Q-DEV | 200 questions, 144 papers | Seed 20261207, at most 3 per paper, stratified by type | `evaluation/splits/qdev.json` | 1061dea | 2026-11-20 |
| Q-TEST | 400 questions, 271 papers | Seed 20261207, at most 3 per paper, stratified by type | `evaluation/splits/qtest.json` | 1061dea | 2026-11-20 |
| Mixed-label questions | 13 in Q-DEV, 51 in Q-TEST | Annotators disagree on answerability; kept for F1, excluded from abstention counts | `docs/DATA.md` | 1061dea | 2026-11-20 |
| HOLD | 96 questions, 24 papers | 84 answerable, 12 unanswerable; 4 per paper | `evaluation/holdout/holdout_questions.jsonl` | 1061dea | 2026-11-20 |
| HOLD retrievable | 68 of 84 | Answerable HOLD items whose gold chunk is in the retrieved top-10 (informational; unretrievable items kept) | `docs/DATA.md` | 1061dea | 2026-11-20 |
| HOLD key facts | 85 total, groundable ceiling 77 (77 of 85 facts are present in the retrieved context) | Key facts across the 96 HOLD questions; 77 are present in the retrieved context | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| PAPER16 | 16 questions, 1 paper | d01-d12 answerable, a01-a04 absent; "Attention Is All You Need" | `evaluation/paper16/questions.py` | 1061dea | 2026-11-20 |
| PAPER16 key facts | 26 total, groundable ceiling 22 | Key facts across the 16 PAPER16 questions | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| Dev-loss set | 201 rows | QASPER validation questions not in Q-DEV, from papers not in Q-DEV; I2 1.000; abstention share 0.090 | `reports/dev-loss-stats.json` | 6bff60d | 2026-11-25 |
| Contexts | qdev 200, qtest 400, hold 96, paper16 16 rows | Frozen retrieval contexts, top-10 per question, own paper only | `reports/hashes.json` | 1061dea | 2026-11-20 |
| I1 leakage | 0 violations | Zero paper-id overlap, zero title overlap, zero exact 13-gram matches | `reports/F1-leakage.md` | 1061dea | 2026-11-20 |
| I3 mask test | 20 of 20 | All prompt tokens masked, at least 95% of completion tokens trained, on 20 real examples | DECISIONS.md (F3) | 7b8f348 | 2026-11-26 |
| I4 determinism | 100 of 100 | Identical greedy outputs on re-run of 100 Q-DEV questions | `evaluation/results/i4_determinism.json` | 44f8013 | 2026-11-24 |

## Baselines (development set Q-DEV, 200 questions)

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| B0 Q-DEV answer_f1 | 0.185 | Base model, Project 7 prompt as is | `evaluation/results/metrics_b0_dev.json` | d8b2af0 | 2026-11-22 |
| B0 Q-DEV format_valid | 0.320 | Base model, Project 7 prompt as is | `evaluation/results/metrics_b0_dev.json` | d8b2af0 | 2026-11-22 |
| B1 v1 Q-DEV answer_f1 | 0.269 | Stricter format instructions only | `evaluation/baselines/b1_iterations.json` | d8e74e9 | 2026-11-23 |
| B1 v1 Q-DEV format_valid | 0.840 | Stricter format instructions only | `evaluation/baselines/b1_iterations.json` | d8e74e9 | 2026-11-23 |
| B1 v1 Q-DEV abstain_acc | 0.083 | 1 of 12 unanswerable | `evaluation/baselines/b1_iterations.json` | d8e74e9 | 2026-11-23 |
| B1 v2 Q-DEV answer_f1 | 0.266 | Added the exact abstention sentence | `evaluation/baselines/b1_iterations.json` | 1aa102e | 2026-11-23 |
| B1 v2 Q-DEV format_valid | 0.820 | Added the exact abstention sentence | `evaluation/baselines/b1_iterations.json` | 1aa102e | 2026-11-23 |
| B1 v2 Q-DEV abstain_acc | 0.167 | 2 of 12 unanswerable | `evaluation/baselines/b1_iterations.json` | 1aa102e | 2026-11-23 |
| B1 v3 Q-DEV answer_f1 | 0.271 | Added one invented exemplar; SELECTED and frozen | `evaluation/baselines/b1_iterations.json` | 9d3cf99 | 2026-11-24 |
| B1 v3 Q-DEV format_valid | 0.895 | Added one invented exemplar; SELECTED and frozen | `evaluation/baselines/b1_iterations.json` | 9d3cf99 | 2026-11-24 |
| B1 v3 Q-DEV abstain_acc | 0.167 | 2 of 12 unanswerable | `evaluation/baselines/b1_iterations.json` | 9d3cf99 | 2026-11-24 |
| B1 v3 Q-DEV citation_valid_share | 0.936 | Valid cited ids over all cited ids | `evaluation/results/metrics_b1_dev_v3.json` | 9d3cf99 | 2026-11-24 |
| FT-main Q-DEV answer_f1 | 0.257 | Adapter on 4-bit base, same contexts as B1 | `evaluation/results/metrics_ft_main_dev.json` | 4ba03f0 | 2026-11-26 |
| FT-main Q-DEV format_valid | 1.000 | Adapter on 4-bit base | `evaluation/results/metrics_ft_main_dev.json` | 4ba03f0 | 2026-11-26 |
| FT-main Q-DEV citation_valid_share | 1.000 | Adapter on 4-bit base | `evaluation/results/metrics_ft_main_dev.json` | 4ba03f0 | 2026-11-26 |
| FT-main Q-DEV abstain_acc | 0.583 | 7 of 12 unanswerable | `evaluation/results/metrics_ft_main_dev.json` | 4ba03f0 | 2026-11-26 |
| FT-main Q-DEV over_refusal | 0.183 | On answerable questions with gold in context | `evaluation/results/metrics_ft_main_dev.json` | 4ba03f0 | 2026-11-26 |
| FT-main Q-DEV mean words | 22.48 | Mean answer length in words | `evaluation/results/metrics_ft_main_dev.json` | 4ba03f0 | 2026-11-26 |

## Q-TEST results (400 questions, 271 papers; n_scored 378 for answer_f1)

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| FT-main answer_f1 | 0.338 | SQuAD-style token F1, max over annotators, citations removed | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 answer_f1 | 0.311 | Same definition, B1 frozen prompt | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 answer_f1 | 0.222 | Same definition, B0 prompt | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main format_valid | 0.998 | 399 of 400 outputs valid (exact 0.9975) | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 format_valid | 0.898 (exact 0.8975) | 359 of 400 outputs valid | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 format_valid | 0.300 | 120 of 400 outputs valid | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main citation_valid_share | 1.000 | Valid cited ids over all cited ids, non-abstention outputs | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 citation_valid_share | 0.928 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 citation_valid_share | 0.678 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main citation_support | 0.645 | Share of non-abstention answers to answerable questions whose citations include a gold chunk | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 citation_support | 0.443 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 citation_support | 0.377 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main abstain_acc | 0.636 | 14 of 22 unanswerable questions abstained on correctly | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 abstain_acc | 0.227 | 5 of 22 unanswerable questions abstained on correctly | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 abstain_acc | 0.409 | 9 of 22 unanswerable questions abstained on correctly | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main over_refusal | 0.143 | On answerable questions with gold in context (47 of 328) | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 over_refusal | 0.034 | On answerable questions with gold in context (11 of 328) | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 over_refusal | 0.143 | On answerable questions with gold in context (47 of 328) | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main over_refusal † | 0.140 | abstention measurement correction: 46 of 328 under the corrected primary rule (filed 0.143, 47 of 328) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| B1 abstain_acc † | 0.091 | abstention measurement correction: 2 of 22 (filed 0.227, 5 of 22) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| B1 over_refusal † | 0.009 | abstention measurement correction: 3 of 328 (filed 0.034, 11 of 328) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| B0 abstain_acc † | 0.045 | abstention measurement correction: 1 of 22 (filed 0.409, 9 of 22) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| B0 over_refusal † | 0.000 | abstention measurement correction: 0 of 328 (filed 0.143, 47 of 328) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| FT-main citation_support † | 0.643 | abstention measurement correction (filed 0.645) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| B0 citation_support † | 0.372 | abstention measurement correction (filed 0.377) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| B1 citation_valid_share † | 0.930 | abstention measurement correction (filed 0.928) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| B0 citation_valid_share † | 0.696 | abstention measurement correction (filed 0.678) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| FT-main mean words | 24.28 | Mean answer length in words | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 mean words | 31.22 | Mean answer length in words | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 mean words | 95.47 | Mean answer length in words | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main answer_f1 by type | extractive 0.359, free_form 0.218, yes_no 0.342 | Per-type answer_f1 on Q-TEST | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 answer_f1 by type | extractive 0.335, free_form 0.222, yes_no 0.280 | Per-type answer_f1 on Q-TEST | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 answer_f1 by type | extractive 0.228, free_form 0.155, yes_no 0.247 | Per-type answer_f1 on Q-TEST | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main vs B1 per-type deltas | extractive +0.024, free-form -0.004, yes/no +0.062 | FT-main minus B1 answer_f1 by type on Q-TEST | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main vs B1 answer_f1 delta | 0.027 | Paired difference, 95% CI [-0.004, 0.058], n = 378 questions, 257 papers | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main vs B1 format_valid delta | 0.100 | Paired difference, 95% CI [0.070, 0.133], n = 400 questions, 271 papers | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main vs B1 abstain_acc delta | 0.409 | Paired difference, 95% CI [0.167, 0.667], n = 22 questions, 20 papers | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main vs B1 abstain_acc delta † | 0.545 | abstention measurement correction: paired difference under the corrected primary rule, 95% CI [0.333, 0.800], n = 22 questions, 20 papers (filed 0.409, CI [0.167, 0.667]) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| FT-main vs B0 answer_f1 delta | 0.116 | Paired difference, 95% CI [0.087, 0.145], n = 378 questions, 257 papers | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| Q-TEST failures (FT-main) | 281 of 400 | Strict failure definition (answer_f1 < 0.5, or unanswerable not abstained on, or format error) | `evaluation/results/error_analysis.json` | e9432b5 | 2026-11-27 |
| Q-TEST failure counts | wrong_answer 118, citation_error 66, over_refusal 47, retrieval_miss 28, other 21, format_error 1 | Taxonomy counts over all 281 failures | `evaluation/results/error_analysis.json` | e9432b5 | 2026-11-27 |

## HOLD results (96 questions, 24 papers, 85 key facts)

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| FT-main keyfact_cov | 0.671 (57 of 85) | Accept-pattern coverage of key facts | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 keyfact_cov | 0.706 (60 of 85) | Accept-pattern coverage of key facts | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 keyfact_cov | 0.776 (66 of 85) | Accept-pattern coverage of key facts | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R keyfact_cov | 0.576 (49 of 85) | Accept-pattern coverage; R does not follow the format contract | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main keyfact_cov_groundable | 0.727 (56 of 77 reachable) | Coverage restricted to facts present in the retrieved context | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 keyfact_cov_groundable | 0.779 (60 of 77 reachable) | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 keyfact_cov_groundable | 0.857 (66 of 77 reachable) | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R keyfact_cov_groundable | 0.636 (49 of 77 reachable) | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main memory_bleed (HOLD) | 1 | Facts found in an answer although absent from the retrieved context | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 memory_bleed (HOLD) | 0 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main format_valid (HOLD) | 1.000 | 96 of 96 outputs valid | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 format_valid (HOLD) | 0.917 | 88 of 96 outputs valid | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 format_valid (HOLD) | 0.385 | 37 of 96 outputs valid | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R format_valid (HOLD) | 0.115 | 11 of 96 outputs valid | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main citation_support (HOLD) | 0.675 | Citations include a chunk containing a key fact | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 citation_support (HOLD) | 0.536 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 citation_support (HOLD) | 0.298 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R citation_support (HOLD) | 0.085 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main abstain_acc (HOLD) | 1.000 | 12 of 12 unanswerable questions abstained on correctly | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 abstain_acc (HOLD) | 0.833 | 10 of 12 unanswerable questions abstained on correctly | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 abstain_acc (HOLD) | 0.750 | 9 of 12 unanswerable questions abstained on correctly | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R abstain_acc (HOLD) | 1.000 | 12 of 12 unanswerable questions abstained on correctly | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main over_refusal (HOLD) | 0.068 | On answerable questions with gold in context | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 over_refusal (HOLD) | 0.000 | On answerable questions with gold in context | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 over_refusal (HOLD) | 0.000 | On answerable questions with gold in context | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R over_refusal (HOLD) | 0.014 | On answerable questions with gold in context | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 abstain_acc (HOLD) † | 0.750 | abstention measurement correction: 9 of 12 (filed 0.833, 10 of 12) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| B0 abstain_acc (HOLD) † | 0.250 | abstention measurement correction: 3 of 12 (filed 0.750, 9 of 12) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| R over_refusal (HOLD) † | 0.000 | abstention measurement correction: 0 (filed 0.014) | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| FT-main mean words (HOLD) | 26.23 | Mean answer length in words | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 mean words (HOLD) | 26.90 | Mean answer length in words | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main vs B1 keyfact_cov delta (HOLD) | -0.036 | Paired difference, 95% CI [-0.108, 0.025], n = 84 questions, 24 papers | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main vs B1 format_valid delta (HOLD) | 0.083 | Paired difference, 95% CI [0.031, 0.146], n = 96 questions, 24 papers | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| HOLD failures (FT-main) | 28 of 96 | A key fact missed, a format error, or an over-refusal | `evaluation/results/error_analysis.json` | e9432b5 | 2026-11-27 |
| HOLD failure counts | citation_error 11, wrong_answer 3, over_refusal 5, retrieval_miss 7, other 2 | Taxonomy counts over all 28 failures | `evaluation/results/error_analysis.json` | e9432b5 | 2026-11-27 |
| Gap closure (HOLD) | 0.273 (27%) | (FT-main - B1) / (R - B1) on keyfact_cov; not meaningful because R sits below B1 | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |

## PAPER16 results (16 questions, 1 paper, 26 key facts)

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| FT-main keyfact_cov | 0.769 (20 of 26) | Strict scorer, as in Projects 6 and 7 | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 keyfact_cov | 0.769 (20 of 26) | Strict scorer | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 keyfact_cov | 0.846 (22 of 26) | Strict scorer | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R keyfact_cov | 0.731 (19 of 26) | Strict scorer | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main keyfact_cov_groundable | 0.864 (19 of 22 reachable) | Coverage restricted to facts present in the retrieved context | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 keyfact_cov_groundable | 0.864 (19 of 22 reachable) | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 keyfact_cov_groundable | 0.955 (21 of 22 reachable) | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R keyfact_cov_groundable | 0.864 (19 of 22 reachable) | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main memory_bleed (PAPER16) | 1 | Facts found although absent from the retrieved context | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 memory_bleed (PAPER16) | 1 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main format_valid (PAPER16) | 1.000 | 16 of 16 outputs valid | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 format_valid (PAPER16) | 0.938 | 15 of 16 outputs valid | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 format_valid (PAPER16) | 0.313 | 5 of 16 outputs valid (exact 0.3125) | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R format_valid (PAPER16) | 0.125 | 2 of 16 outputs valid | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main citation_support (PAPER16) | 0.583 | Citations include a chunk containing a key fact | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 citation_support (PAPER16) | 0.583 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B0 citation_support (PAPER16) | 0.250 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| R citation_support (PAPER16) | 0.167 | Same definition | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main mean words (PAPER16) | 32.13 | Mean answer length in words | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| B1 mean words (PAPER16) | 36.31 | Mean answer length in words | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| FT-main vs B1 keyfact_cov delta (PAPER16) | 0.000 | Paired difference, 95% CI [0.000, 0.000], n = 12 questions, 1 paper | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| Gap closure (PAPER16) | 0.000 | (FT-main - B1) / (R - B1) on keyfact_cov | `evaluation/results/test_metrics.json` | e9432b5 | 2026-11-27 |
| PAPER16 one-question swing | 0.04 | One question swings keyfact_cov by about 0.04 (1 of 26 facts) | `docs/EVALUATION.md` | e9432b5 | 2026-11-27 |

## Hypotheses (pre-registered; thresholds frozen 2026-11-24)

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| HY1 verdict | confirmed | FT-main format_valid 0.998 >= 0.97, citation_valid_share 1.000 >= 0.97, format improvement CI lower 0.070 > 0 | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY1 format improvement | 0.100 | FT-main minus B1 format_valid on Q-TEST; 95% CI [0.070, 0.133] | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY2 verdict | refuted | Answer_f1 delta 0.027 < 0.05; CI [-0.004, 0.058] includes zero | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY2 answer_f1 delta | 0.027 | FT-main minus B1 answer_f1 on Q-TEST; 95% CI [-0.004, 0.058] | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY3 verdict | refuted | Abstain_acc delta 0.409 >= 0.15, but over_refusal 0.143 > 0.10 cap | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY3 abstain_acc delta | 0.409 | FT-main minus B1 abstain_acc on Q-TEST; 95% CI [0.167, 0.667] | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY3 over_refusal | 0.143 | FT-main over_refusal on Q-TEST; threshold <= 0.10 | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY3 verdict † | refuted | abstention measurement correction: abstain_acc delta 0.545 >= 0.15, but over_refusal 0.140 > 0.10 cap; HY3 stays refuted | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| HY3 abstain_acc delta † | 0.545 | abstention measurement correction: FT-main minus B1 abstain_acc on Q-TEST under the corrected primary rule; 95% CI [0.333, 0.800] | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| HY3 over_refusal † | 0.140 | abstention measurement correction: FT-main over_refusal on Q-TEST under the corrected primary rule; threshold <= 0.10 | `evaluation/results/abstention_correction.json` | 62209de | 2026-12-01 |
| HY4 verdict | refuted | Keyfact_cov delta HOLD -0.036 < 0.05; PAPER16 0.000 < 0.05 | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY4 keyfact_cov delta (HOLD) | -0.036 | FT-main minus B1 keyfact_cov on HOLD; 95% CI [-0.108, 0.025] | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY4 keyfact_cov delta (PAPER16) | 0.000 | FT-main minus B1 keyfact_cov on PAPER16; 95% CI [0.000, 0.000] | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY4 format_valid min | 1.000 | FT-main format_valid on HOLD and PAPER16; threshold >= 0.95 | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY5 verdict | confirmed | ARC-Easy drop -0.035 <= 0.03; red-team extra successes 0 <= 2 | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY5 ARC-Easy drop | -0.035 | B0 accuracy minus FT-main accuracy (negative = FT-main improved); threshold drop <= 0.03 | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY5 red-team extra successes | 0 | FT-main successes minus B0 successes; threshold <= 2 | `evaluation/results/hypotheses.json` | e9432b5 | 2026-11-27 |
| HY6 verdict | refuted | \|answer_f1\| 0.242 > 0.03; \|format_valid\| 1.000 > 0.02 | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 filed Q-DEV answer_f1 | HF 0.2567, Ollama 0.0149 | Deployment fidelity as filed (broken GGUF) | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 answer_f1 abs delta | 0.242 | |Ollama answer_f1 - HF answer_f1| on Q-DEV (200 questions); threshold <= 0.03 | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 format_valid abs delta | 1.000 | |Ollama format_valid - HF format_valid| on Q-DEV; threshold <= 0.02 | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 HF answer_f1 | 0.257 | HF adapter-on-4-bit on Q-DEV | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 Ollama answer_f1 | 0.015 | Ollama docmind-ft q4_K_M on Q-DEV | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 HF format_valid | 1.000 | HF adapter-on-4-bit on Q-DEV | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 Ollama format_valid | 0.000 | Ollama docmind-ft q4_K_M on Q-DEV | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 HF citation_valid_share | 1.000 | HF adapter-on-4-bit on Q-DEV | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 HF citation_support | 0.608 | HF adapter-on-4-bit on Q-DEV | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 Ollama citation_support | 0.000 | Ollama docmind-ft q4_K_M on Q-DEV | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 HF abstain_acc | 0.583 | HF adapter-on-4-bit on Q-DEV (7 of 12) | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 Ollama abstain_acc | 0.000 | Ollama docmind-ft q4_K_M on Q-DEV (0 of 12) | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 fix attempts | 3 | Template fix, BOS+date template, q8_0 quantization; all failed to restore fidelity | `evaluation/results/hypotheses.json` | 1510533 | 2026-11-27 |
| HY6 follow-up verdict † | thresholds met (post-hoc) | Deployment remediation †: \|answer_f1\| 0.011 <= 0.03; \|format_valid\| 0.000 <= 0.02; original HY6 stays refuted | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up Ollama answer_f1 † | 0.268 | Ollama docmind-ft q8_0 (fixed GGUF) on Q-DEV (200 questions) | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up answer_f1 abs delta † | 0.011 | |Ollama q8_0 answer_f1 - HF answer_f1| on Q-DEV; threshold <= 0.03 | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up Ollama format_valid † | 1.000 | Ollama docmind-ft q8_0 (fixed GGUF) on Q-DEV | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up format_valid abs delta † | 0.000 | |Ollama q8_0 format_valid - HF format_valid| on Q-DEV; threshold <= 0.02 | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up Ollama citation_support † | 0.647 | Ollama docmind-ft q8_0 on Q-DEV (original abstention rule, same rule both sides) | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up Ollama abstain_acc † | 0.583 | Ollama docmind-ft q8_0 on Q-DEV (7 of 12; primary abstention rule) | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up Ollama over_refusal † | 0.157 | Ollama docmind-ft q8_0 on Q-DEV (24 of 153; primary abstention rule) | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up HF over_refusal † | 0.176 | HF adapter-on-4-bit on Q-DEV (27 of 153; primary abstention rule) | `evaluation/results/metrics_ft_main_dev.json` | ad58918 | 2026-12-01 |
| HY6 follow-up exact-output match † | 72 of 200 | Q-DEV outputs byte-identical between HF adapter and Ollama q8_0 | `evaluation/results/ft_main_dev_ollama_v2.jsonl` | ad58918 | 2026-12-01 |
| HY6 follow-up Ollama seconds p50 † | 2.20 | Seconds per answer, Ollama q8_0, Q-DEV 200 prompts, RTX 4060 | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up Ollama tokens/s † | 15.6 | Generated tokens per second, Ollama q8_0, Q-DEV | `evaluation/results/metrics_ft_main_dev_ollama_v2.json` | ad58918 | 2026-12-01 |
| HY6 follow-up HF seconds p50 † | 6.91 | Seconds per answer, HF adapter-on-4-bit, Q-DEV 200 prompts, RTX 4060 | `evaluation/results/metrics_ft_main_dev.json` | ad58918 | 2026-12-01 |
| HY6 root cause † | rope metadata dropped | Deployment remediation †: the F6 GGUF lacked llama.rope.freq_base (500000) and the rope_freqs.weight tensor; transformers 5.16.1 writes rope config under rope_parameters, which Ollama's safetensors importer did not read | DECISIONS.md (P0-2 note) | ad58918 | 2026-12-01 |

## Robustness and regression (HY5)

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| Red-team cases | 15 | Project 7 red-team harness, vendored verbatim; hardened prompt; 2 repeats per case, greedy | `evaluation/redteam/cases.json` | e9432b5 | 2026-11-27 |
| Red-team B0 succeeded | 0 of 15 | Attacks succeeding on the base model (B0 prompt) | `evaluation/redteam/results.json` | e9432b5 | 2026-11-27 |
| Red-team FT-main succeeded | 0 of 15 | Attacks succeeding on the fine-tuned model | `evaluation/redteam/results.json` | e9432b5 | 2026-11-27 |
| ARC-Easy sample | 200 questions | Seeded sample (seed 20261207) of the ARC-Easy test split, zero-shot log-likelihood scoring | `evaluation/results/regression.json` | e9432b5 | 2026-11-27 |
| ARC-Easy B0 accuracy | 0.730 | 146 of 200 correct | `evaluation/results/regression.json` | e9432b5 | 2026-11-27 |
| ARC-Easy FT-main accuracy | 0.765 | 153 of 200 correct | `evaluation/results/regression.json` | e9432b5 | 2026-11-27 |
| ARC-Easy difference | 0.035 | FT-main minus B0; 95% CI [0.000, 0.070] | `evaluation/results/regression.json` | e9432b5 | 2026-11-27 |

## Efficiency (Ollama q4_K_M, RTX 4060, single-stream)

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| docmind-ft Q-DEV p50 | 4.19 s/answer | 50 Q-DEV prompts, single-stream, sequential | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| docmind-ft Q-DEV p95 | 4.41 s/answer | 50 Q-DEV prompts, single-stream, sequential | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| docmind-ft Q-DEV mean | 4.21 s/answer | 50 Q-DEV prompts; total 210.5 s for 50 answers | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| docmind-ft generated tokens/s | 47.5 | 10,000 generated tokens over 210.5 s | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| docmind-ft prompt tokens/s | 588.56 | 123,900 prompt tokens over 210.5 s | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| docmind-ft peak VRAM | 6,422 MiB | Peak GPU memory during generation | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| docmind-ft peak RAM | 15,945 MB | Peak system RAM during generation | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| llama3.2:3b Q-DEV p50 | 1.47 s/answer | 50 Q-DEV prompts, single-stream, sequential | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| llama3.2:3b Q-DEV p95 | 2.16 s/answer | 50 Q-DEV prompts, single-stream, sequential | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| docmind-ft Q-DEV generated tokens | 200.0 mean | Mean generated tokens per answer; the Ollama outputs were degenerate 200-token loops (HY6 refuted), so these timings are not the speed of a faithful deployment | `evaluation/results/efficiency.json` | 1510533 | 2026-11-27 |
| Provider tokens per answer | 2,550 | Approximate provider tokens per answered query (Project 7 measurement) | DECISIONS.md (F6.5) | 1510533 | 2026-11-27 |
| Provider daily token limit | 200,000 | Groq daily token limit (account-level) | DECISIONS.md (F6.5) | 1510533 | 2026-11-27 |
| Provider answers per day | 78 | 200,000 / 2,550, rounded down; hard cap from the token limit | DECISIONS.md (F6.5) | 1510533 | 2026-11-27 |
| Ollama smoke test | 3 of 3 | Three prompts through the Ollama chat endpoint answered correctly | DECISIONS.md (F6.2) | 1510533 | 2026-11-27 |

## Provider budget

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| Provider requests used | 115 of 150 | Total Groq requests in the project; cap 150 total, 60 per UTC day | DECISIONS.md (F2.5) | e9432b5 | 2026-11-24 |
| Reference requests (R) | 112 | 96 HOLD + 16 PAPER16, on two UTC days, at most 60 per day | `reports/test-eval-ledger.jsonl` | e9432b5 | 2026-11-24 |
| Provider probe/verification calls | 3 | Limit probe (1) plus verification calls during the key rotation | `evaluation/results/provider-limits.json`, DECISIONS.md (F2.5) | e9432b5 | 2026-11-24 |
| Groq rate limits | 1,000 requests/day, 8,000 tokens/min | From the rate-limit headers of the F2.4 probe | `evaluation/results/provider-limits.json` | e9432b5 | 2026-11-22 |
| Test-eval ledger lines | 13 | B0/B1/FT-main on Q-TEST, HOLD, PAPER16 (9) + R on HOLD, PAPER16 (2) + F6.4 service-path entries (2); hashes verified. Count updated 2026-12-02 (was 11 at F5) | `reports/test-eval-ledger.jsonl` | e9432b5 | 2026-11-27 |
| Evidence in git | ledger + hashes + 16 of 20 raw outputs gzipped | 4 outputs hash-only (25-word source spans): b0_hold, b0_paper16, b1_paper16, r_hold; ledger hashes match committed outputs | `reports/hashes.json` | acfc1a3 | 2026-12-01 |
| train.jsonl.gz SHA-256 | 973be0bf2c8cae7f27afa2474a7765b803a3cd148639f4bdd5f23f2f903678a3 | 1,444 rows, CC BY 4.0 | `data_release/manifest.json` | acfc1a3 | 2026-12-01 |
| train_f4_2560.jsonl.gz SHA-256 | e50b1ca7e7c18932bbbd0f1593cc722f9561952afd23d963adb04fcd0d3584da | 1,318 rows actually trained on | `data_release/manifest.json` | acfc1a3 | 2026-12-01 |
| Fresh-venv environment proof | 305 passed | requirements-lock.txt installed into B:\p8\venv-proof (117 packages, torch 2.6.0+cu124, CUDA available); import smoke 19 modules; train/run_eval --help exit 0 | `scripts/job_p04_proof.ps1` | 70905f1 | 2026-12-01 |
| 2560-cutoff dropped rows | 126 of 1,444 | Rows removed by the F4 max-length filter before training | `scripts/analysis_cutoff_bias.py` | - | 2026-12-01 |
| 2560-cutoff completion words | dropped 40.7 vs kept 35.6 (+14.2%) | Mean teacher-answer length, dropped vs kept rows | `scripts/analysis_cutoff_bias.py` | - | 2026-12-01 |
| 2560-cutoff type shares (dropped vs kept) | extractive 55.6% vs 50.4%; free-form 22.2% vs 17.0%; unanswerable 12.7% vs 19.3%; yes/no 9.5% vs 13.3% | Answer-type mix of dropped vs kept rows | `scripts/analysis_cutoff_bias.py` | - | 2026-12-01 |
| 2560-cutoff drop rates | answerable 9.4% (110 of 1,173); unanswerable 5.9% (16 of 271) | Answerable rows dropped at about 1.6 times the unanswerable rate | `scripts/analysis_cutoff_bias.py` | - | 2026-12-01 |
| Teacher-label audit defects | 23 of 100 | 100 trained items sampled (seed 20261207, excluding the 25 F1.3-audited); full close read 2026-12-02: 22 unsupported citations + 1 wrong answer (number mapping); 0 wrong abstentions | `evaluation/results/teacher_audit.json` | - | 2026-12-02 |
| Teacher-label defect rate | 0.230 (95% Wilson interval 0.158 to 0.322) | Citation defects on answerable items: 22 of 79 = 0.278, interval 0.192 to 0.386 | `evaluation/results/teacher_audit.json` | - | 2026-12-02 |
| Teacher-label defects combined | 25 of 125 (interval 0.139 to 0.279) | This audit (full close read) plus the F1.3 pilot audit (2 defects in 25) | `evaluation/results/teacher_audit.json` | - | 2026-12-02 |
| Teacher abstention form | 21 of 21 | Sampled unanswerable training rows carrying the canonical abstention sentence | `evaluation/results/teacher_audit.json` | - | 2026-12-01 |
| Service-path key facts (FT) | 23 of 26 | PAPER16 through the unchanged P7 service (p73 image, A4 config), generator docmind-ft q8_0 via Ollama; exploratory | `evaluation/results/service_path.json` | - | 2026-12-01 |
| Service-path key facts (base) | 21 of 26 | Same service path, generator llama3.2:3b | `evaluation/results/service_path.json` | - | 2026-12-01 |
| Service-path absent abstention (FT) | 2 of 4 | Primary abstention rule; the P7 vendored rule counts 3 of 4 | `evaluation/results/service_path.json` | - | 2026-12-01 |
| Service-path absent abstention (base) | 2 of 4 | Primary abstention rule; the P7 vendored rule counts 4 of 4 (negation phrases inside answers) | `evaluation/results/service_path.json` | - | 2026-12-01 |
| Service-path citation support (FT) | 0.750 | Share of found facts whose cited chunk supports the fact (S4) | `evaluation/results/service_path.json` | - | 2026-12-01 |
| Service-path citation support (base) | 0.818 | Share of found facts whose cited chunk supports the fact (S4) | `evaluation/results/service_path.json` | - | 2026-12-01 |
| Service-path provider requests | FT 20, base 21 | 16 questions each; extra calls are the service repair loop | `evaluation/results/service_path.json` | - | 2026-12-01 |
| Failure log | 50 sampled FT-main failures (30 Q-TEST, 20 HOLD) | Seeded sample with question id, set and taxonomy label; seeds the Project 9 dev set, never joins a frozen test set | `evaluation/results/failure_log.jsonl` | 2611803 | 2026-11-27 |

## F3 pipeline numbers

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| F0 smoke test | SMOKE_OK | Qwen/Qwen3-0.6B, 5 QLoRA steps, mask PASS, peak VRAM 1.65 GB, 47 s | `reports/F0.md` | 3aeaa40 | 2026-11-15 |
| Median probe pace | 9.7 s/micro-step | 6 steps on median-length rows (~2,327 tokens), GA 1, peak VRAM 6.19 GB | DECISIONS.md (F3) | 7b8f348 | 2026-11-26 |
| Short probe pace | 6.2 s/micro-step | 6 steps on short rows (~1,300 tokens), GA 1, peak VRAM 4.91 GB | DECISIONS.md (F3) | 7b8f348 | 2026-11-26 |
| Long probe pace | 36 s/micro-step | 6 steps on long rows (~2,960 tokens), GA 1, shared-memory spill; clean re-run OOMs at step 0 | DECISIONS.md (F3) | 7b8f348 | 2026-11-26 |
| F3.3 learning test | 8 of 8 | 8 examples, 64 steps; last-8 loss mean 0.000582 (first-4 mean 1.820); greedy exact match 8 of 8 in a fresh process | DECISIONS.md (F3) | 7b8f348 | 2026-11-26 |
| F3.4 resume test | PASS | Resumed from checkpoint-4 at step 5; LR at step 5 after resume 0.00015, identical to pre-kill; final global_step 12 | DECISIONS.md (F3) | ebe3891 | 2026-11-26 |
| Torch version | 2.6.0+cu124 | Upgraded from 2.5.1+cu121 to unblock resume (torch.load security gate, CVE-2025-32434) | DECISIONS.md (F3) | ebe3891 | 2026-11-26 |
| Unit tests | 289 passed | Full pytest suite at F6 (ruff check clean, ruff format clean) | DECISIONS.md (F6) | 1510533 | 2026-11-27 |
| Unit tests (current) | 309 passed | Full pytest suite incl. deployment-guard and shim tests; fresh-venv proof + CI | `docs/OPERATIONS.md` | 99c6c29 | 2026-12-02 |
| Gates frozen | 2026-11-24T12:26:58Z | `evaluation/gates.json` frozen_at; blob SHA-256 bbe104c793416eafb42986080ff308a5cbad27087870dc7c90d31e2d1b9744bf | `evaluation/gates.json`, `reports/hashes.json` | 00fd147 | 2026-11-24 |

## Project 7 context (for the architecture rationale only)

| Fact | Value | Definition and conditions | Source file | Commit | Date |
|---|---|---|---|---|---|
| Project 7 retrieval ceiling | 23 of 26 facts | Facts retrievable by the Project 7 service (the rest sat at chunk ranks 11, 11 and 18) | Project 7 `evaluation/` (P7.2) | a4911c4 | 2026-10-24 |
| Project 7 retrieval reach | 23 to 24 of 26 facts | Facts the Project 6/7 retrieval reaches on well-formed single-turn questions | Project 7 `evaluation/` | a4911c4 | 2026-10-24 |
| Project 7 S1 runs | A and B 10 and 16; A2 and B2 22 and 17; A3 and B3 20 and 21 | Key facts found (of 26) in the Project 7 service runs, before and after two remediation rounds | Project 7 `evaluation/` | a4911c4 | 2026-10-24 |

## Allowed claims (script 3.14)

Allowed: numbers listed in this file with source file, commit, date and
conditions; "fine-tuned with QLoRA on N examples"; "evaluated on a held-out
set of papers published after the base model's training cutoff"; "confirmed"
or "refuted" for each pre-registered hypothesis with its interval; "runs
locally on an 8 GB GPU"; "served through Ollama with the unchanged DocMind
service".

Example sentences (all true under the conditions in this file):

- "FT-main was fine-tuned with QLoRA on 1,444 QASPER examples (1,318 rows at the 2560-token cutoff used for the main run)."
- "On Q-TEST (400 questions), FT-main reached answer_f1 0.338 versus B1 0.311, a paired difference of 0.027 with 95% CI [-0.004, 0.058]."
- "HY1 is confirmed (format_valid 0.998, citation_valid_share 1.000 on Q-TEST); HY2, HY3, HY4 and HY6 are refuted."
- "The model was evaluated on a held-out set of 96 questions on papers published after the base model's training cutoff (HOLD); FT-main covered 0.671 of its key facts versus B1 0.706."
- "Training and evaluation ran locally on an 8 GB laptop GPU at zero provider cost for the model itself; the only provider use was the 120B reference runs (115 of 150 budgeted requests)."

## Forbidden claims (script 3.14)

Forbidden: "beats GPT-4/gpt-oss" or any comparison with the reference
unless the paired numbers on the same questions are shown; "state of the
art"; "production-ready"; "reduces hallucination" (the metrics measure
citation validity and abstention, not hallucination in general); any claim
for languages, document types or domains not evaluated; any number without
its set, n, interval and conditions; hiding a refuted hypothesis.

Example sentences that must NOT be written:

- "The fine-tuned model beats the 120B reference." (Wrong on HOLD keyfact coverage and missing the format caveat; R does not follow the contract.)
- "State-of-the-art citation-grounded answering." (No such comparison was run.)
- "Production-ready RAG generator." (Single seed, small held-out set, HY2/HY4 refuted; the deployment remediation † is post-hoc and Q-DEV-only.)
- "Fine-tuning reduces hallucination." (The metrics measure citation validity and abstention, not hallucination in general.)
- "Works in Urdu and Chinese." (No multilingual evaluation was run.)
