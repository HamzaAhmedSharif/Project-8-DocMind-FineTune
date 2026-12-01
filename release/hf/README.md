# DocMind-FT — QLoRA adapter for Llama 3.2 3B Instruct (DRAFT — NOT PUBLISHED)

**Status: DRAFT.** This model card is a local draft prepared in F6. Publication
requires Hamza's review and his explicit "publish" ([H7]). Nothing here has
been uploaded anywhere.

## What this is

A QLoRA fine-tune of `meta-llama/Llama-3.2-3B-Instruct` (revision
`0cb88a4f764b7a12671c53f0838cd831a0843b95`) for citation-grounded answering
with calibrated abstention, trained on QASPER-derived teacher data
(Project 8, DocMind). The adapter is LoRA r=16, alpha=32, dropout 0.05,
targets q/k/v/o/gate/up/down, trained 2 epochs (180 steps, GA 16) on
1,318 rows (max_length cutoff 2560; the 21 longest rows of the 1,444-row
set were dropped after the 2816-cutoff run OOM'd on the 8 GB card).
Training data: `data_release/train_f4_2560.jsonl.gz`, SHA-256 `e50b1ca7e7c18932bbbd0f1593cc722f9561952afd23d963adb04fcd0d3584da`.

## Intended use

Research / demonstration of citation-grounded QA with abstention on
scientific papers. Not a general-purpose chat model.

## Measured results (F5, sealed test sets)

- Q-TEST (400): answer_f1 0.338, format_valid 0.9975,
  citation_valid_share 1.000, citation_support 0.645,
  abstain_acc 0.636 (14/22), over_refusal 0.143.
- HOLD (96): format_valid 1.0, citation_valid_share 1.0,
  citation_support 0.675, abstain_acc 1.0 (12/12), over_refusal 0.068.
- PAPER16 (16): format_valid 1.0, citation_valid_share 1.0,
  citation_support 0.583, abstain_acc 1.0, over_refusal 0.0.
- Hypotheses: HY1 confirmed (format/citation gates), HY2 refuted
  (answer_f1 +0.027 < 0.05), HY3 refuted (over_refusal 0.143 > 0.1 cap),
  HY4 refuted (keyfact_cov delta -0.036 hold / 0.0 paper16),
  HY5 confirmed (no ARC-Easy regression).

## Deployment fidelity (F6, HY6) — REFUTED

The Ollama q4_K_M / q8_0 deployment of the merged model does NOT
faithfully reproduce the HF adapter on long (~2,500-token) prompts:
it degenerates into repetition on Q-DEV (answer_f1 0.0149 vs HF 0.2567;
format_valid 0.0 vs 1.0). The HF adapter (this release) is the
reference; use it via transformers + PEFT, not the Ollama GGUF build,
until HY6 is fixed. See the project F6 report for the full diagnosis.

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
model = PeftModel.from_pretrained(base, "path/to/this/adapter")
```

## Limitations

- Trained on QASPER (scientific papers) only; do not expect general
  knowledge or other domains.
- Abstention is calibrated on the training distribution; over-refusal
  on Q-TEST is 0.143 (above the 0.1 cap).
- Answer F1 gains over the base prompt (B1) are small (+0.027 on Q-TEST).
- The merged/Ollama deployment is not faithful on long prompts (HY6).

## License / attribution

- Adapter weights: MIT (see LICENSE).
- Base model: Meta Llama 3.2 Community License (see NOTICE).
- Training data derived from QASPER (see QASPER.md); QASPER is used
  under its license for research.
