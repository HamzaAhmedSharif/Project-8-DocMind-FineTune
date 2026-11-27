# Project 9 hand-off

Project 9 (January 2027) reuses the evaluation set built here for the
P5-to-P9 comparison. This page is the one-page hand-off: what to reuse,
what must not change, and the open questions the results raise.

## What Project 9 reuses

- **The frozen HOLD set** (`evaluation/holdout/holdout_questions.jsonl`,
  SHA-256 `43b7637e2841b81eef50e8745b7275f2abeadaec5af975c3423e631a5be6a8b3`):
  96 questions on 24 post-cutoff papers, 85 key facts. The Project 9
  anchor.
- **PAPER16** (`evaluation/paper16/questions.py`): 16 questions on
  "Attention Is All You Need", 26 key facts.
- **The contexts** (`evaluation/contexts/contexts_{qdev,qtest,hold,paper16}.jsonl`):
  frozen top-10 retrieval per question, own paper only, with hashes in
  `reports/hashes.json`.
- **The splits** (`evaluation/splits/qdev.json`, `qtest.json`): question
  ids only, seed 20261207, hashes in `evaluation/gates.json`.
- **The harness** (`scripts/run_eval.py`, `docmind_ft/metrics.py`):
  greedy decoding, batch size 1, one JSON line per question; the metrics
  of script 3.8 including `keyfact_cov`, `groundable_ceiling`,
  `keyfact_cov_groundable` and `memory_bleed`.
- **The bootstrap code** (`scripts/final_eval_compute.py`): paper-cluster
  bootstrap, 10,000 resamples, seed 20261207, 95% percentile intervals.
- **The B1 prompt** (`evaluation/baselines/b1_frozen.txt`, SHA-256
  `f8ca1d4a374c421563abda09663907ff4880d6568d88021c0eb0e9206c4b7454`):
  the best-effort prompting baseline, frozen.
- **The ledger discipline** (`reports/test-eval-ledger.jsonl`): one line
  per (model, split); test sets are evaluated once per pre-declared
  model (gate I7). New test sets get their own ledger lines and the
  one-shot rule.
- **The gate style** (`evaluation/gates.json`): pre-registered hypotheses
  with thresholds and intervals, frozen before any model is trained.
- **The failure log** (`evaluation/results/failure_log.jsonl`): 50
  sampled FT-main failures (30 Q-TEST, 20 HOLD) with question id, set
  and taxonomy label. This is the Project 9 development-set seed. It
  never joins a frozen test set.

## What must not change

- **Hashes.** The HOLD file, the splits, the contexts and `gates.json`
  are frozen. Any edit to them is a Class C item (needs Hamza). Verify
  with `scripts/check_gates.py --verify-freeze` before starting.
- **The test sets.** Q-TEST, HOLD and PAPER16 are evaluated once per
  pre-declared model. A new model gets one run per set, recorded in the
  ledger. Never retune or reselect after seeing test numbers.
- **The frozen B1 prompt.** It is the comparator for every hypothesis;
  do not edit it.
- **The failure log is a dev-set seed, not a test set.** Growing a test
  set from failures would break the pre-registration.

## Open questions the results raise

- **Does the evidence gate of Project 7 explain the gap to the
  reference?** On HOLD, FT-main covers 0.671 of key facts and B1 0.706,
  while the 120B reference covers 0.576 — but R does not follow the
  citation/format contract (format_valid 0.115), so the comparison is
  not a quality ceiling. The Project 7 evidence gate (which filters
  chunks instead of gating on the top-1 score) may explain part of the
  gap between the generator's output and what retrieval can supply
  (groundable ceiling 77 of 85 facts). Project 9 should test whether a
  fixed gate changes the generator ranking.
- **Is the Q-TEST gain a format effect?** FT-main improves answer_f1 by
  0.027 over B1 (CI [-0.004, 0.058]) but does not beat B1 on held-out
  keyfact coverage (-0.036 on HOLD). The gain may be mostly format and
  citation discipline rather than new knowledge. Project 9 should test
  whether a stronger generator (or a reranker) closes the HOLD gap.
- **Why does the fine-tune over-refuse?** FT-main over_refusal is 0.143
  on Q-TEST (threshold 0.10) while B1 is 0.034. The abstention training
  (case A with gold removed, p0) may be too aggressive. Project 9
  should test whether a lower abstention share in training, or a
  confidence threshold, fixes it without losing abstention accuracy.
- **Why does the Ollama deployment degenerate on long prompts?** HY6
  was refuted; the merged-weights to GGUF pipeline is the suspect
  (template and quantization ruled out). Project 9 should determine
  whether the merged bf16 model itself, or the llama.cpp conversion,
  is at fault — by running the merged model on a long prompt in HF
  (needs a larger GPU) or by testing a different GGUF conversion.
- **Is the distillation effect real?** FT-nodistill was never trained,
  so the distillation vs human-target comparison is unavailable.
  Project 9 could train it (same configuration, `data/train_nodistill.jsonl`).

## Resources

- Repository: `HamzaAhmedSharif/Project-8-DocMind-FineTune`.
- Review pack: `reports/REVIEW-PACK.md` (local-only). Every number:
  `docs/FACTS.md`. Decisions: `DECISIONS.md`.
- Model (publication pending [H7]): `HamzaAhmedSharif/Llama-3.2-3B-DocMind-Grounded-QLoRA`.
- Contact: the Project 8 executor (Sol) and Hamza Ahmed Sharif.
