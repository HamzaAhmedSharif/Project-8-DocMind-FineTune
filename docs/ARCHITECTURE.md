# Architecture

## Diagram (script 3.2)

```
QASPER train/dev/test ──> data builder (chunk 150/25, MiniLM retrieval, gold mapping)
                              │
                              ├──> teacher: local qwen3:8b + verification vs human answers
                              │
                              └──> train.jsonl (prompt v2 + target)
                                        │
                                        └──> QLoRA training: Llama 3.2 3B, NF4, LoRA r16
                                                  │
                                                  └──> adapter (runs/ft-main)
                                                            │
                                                            ├──> merge bf16, Ollama quantize q8_0
                                                            │         │
                                                            │         └──> Ollama /v1 endpoint
                                                            │                   │
                                                            │                   └──> Project 7 service, unchanged
                                                            │
                                                            └──> evaluation harness (HF backend)
                                                                      │
                                                                      └──> Q-TEST / HOLD / PAPER16
Held-out papers ──> evaluation harness
120B reference (Groq, HOLD/PAPER16 only) ──> evaluation harness
```

All stages that need the same context use one frozen `contexts.jsonl` per
split (retrieved chunks with ids, scores, pages), so baselines, fine-tuned
models and the teacher see identical inputs.

## Data flow

1. **QASPER** (train 888 papers / 2,593 questions, validation 281 / 1,005,
   test 416 / 1,451) is chunked (150 words, 25 overlap) into 46,411 chunks.
2. Each question retrieves its top-10 chunks from its **own paper only**
   (fastembed `all-MiniLM-L6-v2`, exact cosine). Gold chunks are mapped
   from the human evidence annotations.
3. The **teacher** (local `qwen3:8b`) writes a target answer from the
   prompt plus a hint block (the human answer and the supporting chunk ids);
   the student never sees the hint. Targets pass verification V1-V4
   (format, cites a gold chunk, correct against the human answer, not a
   near-copy). 1,444 of 2,372 teacher rows are kept.
4. **Training** is QLoRA on Llama 3.2 3B Instruct: 4-bit NF4 base, LoRA
   r=16 on all linear projections, loss on completion tokens only.
   The main run used 1,318 rows (2560-token cutoff), 180 steps, 2 epochs.
5. **Evaluation** is the harness (`scripts/run_eval.py`, `docmind_ft/metrics.py`):
   greedy decoding, batch size 1, one JSON line per question with the raw
   output, token counts, seconds, canary, model id and revision.
6. **Deployment** merges the adapter into bf16 weights and imports them
   into Ollama as `docmind-ft` (q8_0). The original q4_K_M artifact did
   not faithfully reproduce the HF adapter on long prompts (HY6 refuted)
   because its GGUF lacked the Llama 3 rope metadata; the post-hoc
   deployment remediation † restores the rope fields and meets both
   HY6 thresholds on Q-DEV (|answer_f1| 0.011, |format_valid| 0.000).
   The HF adapter remains the reference for the reported results.

## Why each choice (links to DECISIONS.md)

- **Task — citation-grounded answering with calibrated abstention.**
  Project 7 measured where its answer quality was lost (generator-side
  grounding and refusal behavior) and that its capacity is provider-bound.
  Query rewriting was rejected: Project 6 and 7 retrieval already reaches
  23 to 24 of 26 facts, so a rewriter has almost no headroom, and testing
  it honestly needs conversational data DocMind does not have. Free
  summarization was rejected: no objective ground truth and no
  pre-registered metric that is not an LLM judge. (DECISIONS.md, F0:
  "Task — citation-grounded, query-focused answering with calibrated
  abstention".)
- **Base model — Llama 3.2 3B Instruct.** The roadmap's primary; small
  enough for an 8 GB card with QLoRA, instruct-tuned, gated under the
  Llama 3.2 Community License (accepted by Hamza, [H3]). The ladder
  (Qwen3-4B, Phi-4-mini) was never needed. (DECISIONS.md, F0: "Base model".)
- **Data — QASPER with a local teacher.** Human-annotated evidence and
  answers make correctness verifiable without an LLM judge. The teacher
  is local `qwen3:8b` (Apache-2.0); the Groq provider is never used for
  training data (its daily token limit makes that infeasible).
  (DECISIONS.md, F0: "Data — QASPER (CC BY 4.0) with a local teacher".)
- **Three test sets with different jobs.** Q-TEST (statistical power,
  in-distribution), HOLD (the only set a model cannot have seen; the
  Project 9 anchor), PAPER16 (continuity with Projects 6 and 7; the
  famous-paper confound). Headline claims rest on HOLD and Q-TEST
  together, never on PAPER16 alone. (DECISIONS.md, F0: "Three test sets".)
- **Comparator — best-effort prompting baseline (B1), not a straw man.**
  B1 gets three prompt iterations tuned on Q-DEV and is frozen before any
  test run. A fine-tuning result that only improves on a naive prompt proves
  little. (DECISIONS.md, F0: "Comparator is a best-effort prompting
  baseline (B1), not a straw man".)
- **Everything runs locally at zero cost.** RTX 4060, 8 GB. The ladder
  if the local path failed (WSL2, then Kaggle) was never needed.
  (DECISIONS.md, F0: "Everything runs locally at zero cost".)
- **Integration without changing Project 7.** Merge, quantize, import
  into Ollama, point the unchanged service at Ollama's OpenAI-compatible
  endpoint. Project 7 is frozen; it was read, never modified.
  (DECISIONS.md, F0: "Integration without changing Project 7".)
- **Pre-registration and one-shot testing.** Hypotheses, thresholds,
  metrics, splits and statistics were committed before any model was
  trained (gate freeze, 2026-11-24); test sets are touched once per model
  (gate I7). (DECISIONS.md, F0: "Pre-registration and one-shot testing".)
- **Retrieval scoped to each question's own paper.** The top-10 comes
  from that paper's chunks only, so the generator is evaluated on
  retrieval within a document, not on finding the right paper.
  (DECISIONS.md, F1: "Retrieval is scoped to each question's own paper".)
- **Distilled targets.** The teacher pilot passed the pre-registered bar
  (pass rate 0.558 on gold rows, at least 0.45 required; audit 23 of 25
  acceptable), so training uses distilled targets; Option A (human-answer
  targets) is the `train_nodistill.jsonl` file, whose model was never
  trained. (DECISIONS.md, F1: "Distilled targets for training data".)
- **F4 cutoff 2560 (after trying 2816).** Long rows (2,917-3,041 tokens)
  do not fit the 8 GB card for training; the 2816 set failed four times
  (eval OOM, then training OOM), so the 2560 set (1,318 rows) was used.
  Filter, never truncate. (DECISIONS.md, F4: "F4 max_length cutoff 2816"
  and the F4 completion record.)
- **Ollama deployment: HY6 refuted, then remediated post-hoc.** Three
  F6 fix attempts (template, BOS+date template, q8_0 quantization)
  failed because the GGUF conversion dropped the Llama 3 rope metadata
  (transformers 5.x `rope_parameters` vs Ollama's importer). The
  deployment remediation † restores the rope fields, rebuilds at
  q8_0, and meets both HY6 thresholds on Q-DEV; HY6 stays refuted as
  pre-registered. The HF adapter remains the reference.
  (DECISIONS.md, F6 and the P0-2 note.)
