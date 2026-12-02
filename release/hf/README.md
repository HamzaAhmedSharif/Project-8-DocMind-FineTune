---
license: llama3.2
base_model: meta-llama/Llama-3.2-3B-Instruct
base_model_relation: adapter
datasets:
  - allenai/qasper
language:
  - en
pipeline_tag: text-generation
library_name: peft
tags:
  - qlora
  - fine-tuning
  - rag
  - citation-grounding
  - abstention
  - qasper
  - llama-3
---

# DocMind-FT — QLoRA adapter for Llama 3.2 3B Instruct

Code, training-data release, and the full pre-registered evaluation:
https://github.com/HamzaAhmedSharif/Project-8-DocMind-FineTune
The adapter weights are distributed under the Llama 3.2 Community
License (see LICENSE and NOTICE); the project code is MIT-licensed in
the GitHub repository.

## What this is

A QLoRA fine-tune of `meta-llama/Llama-3.2-3B-Instruct` (revision
`0cb88a4f764b7a12671c53f0838cd831a0843b95`) for citation-grounded answering
with calibrated abstention, trained on QASPER-derived teacher data
(Project 8, DocMind). The adapter is LoRA r=16, alpha=32, dropout 0.05,
targets q/k/v/o/gate/up/down, trained 2 epochs (180 steps, GA 16) on
1,318 rows (2560-token cutoff; 126 of the 1,444 rows were dropped
after the 2816-cutoff run OOM'd on the 8 GB card).
Training data: `data_release/train_f4_2560.jsonl.gz`, SHA-256 `e50b1ca7e7c18932bbbd0f1593cc722f9561952afd23d963adb04fcd0d3584da`.

## Intended use

Research / demonstration of citation-grounded QA with abstention on
scientific papers. Not a general-purpose chat model.

## Measured results (F5, sealed test sets)

- Q-TEST (400): answer_f1 0.338, format_valid 0.9975,
  citation_valid_share 1.000, citation_support 0.643 †,
  abstain_acc 0.636 (14/22), over_refusal 0.140 †.
  († abstention measurement correction, 2026-12-01: the original
  scorer counted negation phrases inside answers as refusals;
  originally filed citation_support 0.645, over_refusal 0.143.
  FT-main's abstention accuracy is unchanged; the baselines' was
  overstated. See the project README.)
- HOLD (96): format_valid 1.0, citation_valid_share 1.0,
  citation_support 0.675, abstain_acc 1.0 (12/12), over_refusal 0.068,
  keyfact_cov 0.671 (B1 0.706, raw base B0 0.776 — the fine-tune did
  not beat the prompting baseline on held-out coverage; HY4 refuted).
- PAPER16 (16): format_valid 1.0, citation_valid_share 1.0,
  citation_support 0.583, abstain_acc 1.0 (4/4), over_refusal 0.0,
  keyfact_cov 0.769 (B1 0.769, B0 0.846).
- Service path (exploratory): through the unchanged P7 RAG
  service, 23/26 PAPER16 key facts vs the raw base model's
  21/26; absent-question abstention 2/4 (primary rule).
- Hypotheses: HY1 confirmed (format/citation gates), HY2 refuted
  (answer_f1 +0.027 < 0.05), HY3 refuted (over_refusal 0.140 † > 0.1 cap),
  HY4 refuted (keyfact_cov delta -0.036 hold / 0.0 paper16),
  HY5 confirmed (no ARC-Easy regression).

## Deployment fidelity (F6, HY6) — REFUTED as filed; remediated post-hoc †

As filed, the Ollama deployment did NOT faithfully reproduce the HF
adapter on long (~2,500-token) prompts: it degenerated on Q-DEV
(answer_f1 0.0149 vs HF 0.2567; format_valid 0.0 vs 1.0), so HY6
stays refuted. The cause was found post-hoc (2026-12-01): Ollama's
safetensors importer silently dropped the Llama 3 RoPE metadata
(rope_theta / rope_scaling live under `rope_parameters` in current
transformers configs), producing a GGUF with default positional
encoding. After patching the merged config and rebuilding at q8_0,
the Ollama deployment reproduces the adapter on Q-DEV within the
pre-registered tolerances (answer_f1 0.268 vs HF 0.257, |diff| 0.011;
format_valid 1.000 vs 1.000) — a post-hoc follow-up measurement,
not a re-run of HY6. The HF adapter (this release) remains the
reference.

## Usage (transformers + PEFT)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    revision="0cb88a4f764b7a12671c53f0838cd831a0843b95",
    load_in_4bit=True,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "HamzaAhmedSharif/Llama-3.2-3B-DocMind-Grounded-QLoRA")
```

## Limitations

- Trained on QASPER (scientific papers) only; do not expect general
  knowledge or other domains.
- Abstention is calibrated on the training distribution; over-refusal
  on Q-TEST is 0.140 † (above the 0.1 cap).
- Answer F1 gains over the base prompt (B1) are small (+0.027 on Q-TEST).
- The Ollama deployment needed a post-hoc RoPE-metadata fix to
  reproduce the adapter (HY6 refuted as filed; see above).
- The 2560-token training cutoff dropped longer, more extractive
  answers (dropped answers average 40.7 words vs 35.6 kept, +14.2%).
- Teacher labels carry a measured citation defect rate of 0.278
  on answerable items (22 of 79 audited items cite a chunk that
  does not fully support the claim; full close read of 100 items,
  2026-12-02; 1 wrong answer, 0 wrong abstentions).

## License / attribution

- Adapter weights: Llama 3.2 Community License (see LICENSE).
  Project code is MIT-licensed in the GitHub repository.
- Base model: Meta Llama 3.2 Community License (see NOTICE).
- Training data derived from QASPER (see QASPER.md); QASPER is used
  under its license for research.
