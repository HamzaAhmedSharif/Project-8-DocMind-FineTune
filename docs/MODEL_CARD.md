# Model Card — Llama-3.2-3B-DocMind-Grounded-QLoRA

**Publication status:** see [`RELEASE-STATUS.md`](RELEASE-STATUS.md).
This card describes the adapter packaged in `release/hf/`.

## Model details

- **Name**: `HamzaAhmedSharif/Llama-3.2-3B-DocMind-Grounded-QLoRA`
  (the name must start with "Llama" under the Llama 3.2 Community License).
- **Base model**: `meta-llama/Llama-3.2-3B-Instruct`, revision
  `0cb88a4f764b7a12671c53f0838cd831a0843b95`.
- **Adapter**: QLoRA, r=16, alpha=32, dropout 0.05, on all linear
  projections; BF16 safetensors, 48,680,136 bytes.
- **Built with Llama.** Llama 3.2 is licensed under the Llama 3.2
  Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
- **Developer**: Hamza Ahmed Sharif. **License of the adapter**: the
  adapter weights are released under the same Llama 3.2 Community License
  terms as the base model (the adapter is a derivative of a Llama model).
- **Seed**: 20261207. **Training**: 180 steps, 2 epochs, 1,318 rows
  (2560-token cutoff), learning rate 0.0002, cosine, effective batch 16.

## Intended use

Citation-grounded, query-focused answering over retrieved scientific
text, with calibrated abstention. The model answers a question from the
retrieved context it is given, in one to three sentences with citations
(`[cN]`), or abstains with the fixed sentence "I could not find relevant
information in the indexed documents." when the evidence does not support
an answer. It is the generator step of the DocMind RAG pipeline
(Project 7).

## Out of scope

- General chat, summarization, or answering without retrieved context.
- Any language, document type or domain not evaluated (only English
  scientific text was evaluated).
- Production use. The original Ollama deployment (q4_K_M) did not faithfully
  reproduce this adapter (HY6 refuted); the post-hoc deployment
  remediation † reproduces it within tolerance on Q-DEV at q8_0.
  Use the HF adapter (base + adapter) for the reported results.

## Training data

QASPER (CC BY 4.0; Dasigi et al., 2021). 1,444 distilled examples from
QASPER train: the local `qwen3:8b` teacher (Apache-2.0) wrote targets
from the prompt plus a hint block (the human answer and supporting chunk
ids); targets were verified against the human answers (V1-V4) and the
teacher pass rate on gold rows was 0.558. The derived training data is
released in `data_release/` under CC BY 4.0: `train.jsonl.gz`
(1,444 rows, SHA-256 `973be0bf2c8cae7f27afa2474a7765b803a3cd148639f4bdd5f23f2f903678a3`) and
`train_f4_2560.jsonl.gz` (the 1,318 rows actually trained on,
SHA-256 `e50b1ca7e7c18932bbbd0f1593cc722f9561952afd23d963adb04fcd0d3584da`). See `docs/DATA.md`.

## Evaluation

Test sets were evaluated exactly once per pre-declared model (gate I7).
Intervals are 95% paper-cluster bootstrap (10,000 resamples, seed
20261207). Full tables in `evaluation/results/test_metrics.json`;
hypotheses in `evaluation/results/hypotheses.json`.

| Hypothesis | Outcome | Key numbers |
|---|---|---|
| HY1 format and grounding (Q-TEST) | confirmed | format_valid 0.998, citation_valid_share 1.000; format improvement 0.100, CI [0.070, 0.133] |
| HY2 answer quality (Q-TEST) | refuted | answer_f1 delta 0.027, CI [-0.004, 0.058] (includes zero); threshold +0.05 |
| HY3 abstention (Q-TEST) | refuted | abstain_acc delta 0.409, CI [0.167, 0.667]; over_refusal 0.143 > 0.10 cap |
| HY4 clean-paper generalization (HOLD) | refuted | keyfact_cov delta -0.036, CI [-0.108, 0.025]; threshold +0.05 |
| HY5 robustness and regression | confirmed | ARC-Easy +0.035 (improvement, no regression); red-team extra successes 0 of 15 |
| HY6 deployment fidelity (Q-DEV) | refuted | \|answer_f1\| 0.242; \|format_valid\| 1.000; thresholds 0.03 / 0.02. Post-hoc remediation † meets both thresholds (\|answer_f1\| 0.011, \|format_valid\| 0.000) |

Q-TEST (400 questions): FT-main answer_f1 0.338, format_valid 0.998,
citation_valid_share 1.000, citation_support 0.645, abstain_acc 0.636,
over_refusal 0.143. B1: 0.311, 0.898, 0.928, 0.443, 0.227, 0.034.

The abstention measurement correction † (2026-12-01) recomputes
abstain_acc and over_refusal from the sealed outputs under a corrected
rule, because the filed scorer counted any negation phrase in an answer
as an abstention. Corrected Q-TEST values: FT-main abstain_acc 0.636,
over_refusal 0.140; B1 0.091, 0.009; B0 0.045, 0.000. The HY3
abstain_acc delta corrects to 0.545, CI [0.333, 0.800], and
over_refusal 0.140 still exceeds the 0.10 cap, so HY3 stays refuted.

Service path (exploratory, 2026-12-01): through the unchanged P7
service, FT scored 23 of 26 PAPER16 key facts against the raw
base's 21 of 26, with absent abstention 2 of 4 for both under
the primary rule. See `docs/EVALUATION.md`.
See `evaluation/results/abstention_correction.json`.

HOLD (96 questions, 85 key facts): FT-main keyfact_cov 0.671 (57 of 85),
groundable 0.727 (56 of 77 reachable), format_valid 1.000. B1: 0.706
(60 of 85), 0.779 (60 of 77 reachable), 0.917.

The fine-tune improves format, citation validity and abstention accuracy,
but did not clear the pre-registered bars for answer-quality gain,
over-refusal, or keyfact coverage on held-out papers. The 120B reference
(R) does not follow the citation/format contract (format_valid 0.115 on
HOLD), so it is not a quality ceiling.

## Limitations

- One base model, one seed, one training recipe; no ablation was trained.
- The held-out set is small (96 questions, 24 papers) and was authored by
  an agent with scripted verification and a human spot check.
- QASPER is a public benchmark a base model may have seen; contamination
  cannot be ruled out on Q-TEST.
- Dev-loss evaluation was disabled during the main training run, so
  training-health gate TH2 was not measured.
- The original Ollama deployment degenerated on long prompts (HY6
  refuted) because its GGUF lacked the Llama 3 rope metadata; the
  deployment remediation † fixes the artifact (q8_0) and meets the
  HY6 thresholds on Q-DEV, post-hoc. Fidelity beyond Q-DEV and other
  quantizations is unmeasured.
- The raw base model covers more key facts than the fine-tune on
  held-out papers (HOLD 0.776 vs 0.671; PAPER16 0.846 vs 0.769). The
  fine-tune's answers are far shorter (24.28 vs 95.47 mean words on
  Q-TEST), so this is a terseness/format trade; HY4 is refuted.

## How to load

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    revision="0cb88a4f764b7a12671c53f0838cd831a0843b95",
    torch_dtype=torch.bfloat16,
)
model = PeftModel.from_pretrained(base, "HamzaAhmedSharif/Llama-3.2-3B-DocMind-Grounded-QLoRA")
model.eval()
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
```

Hardware used: RTX 4060 (8 GB VRAM), 16 GB RAM. The adapter loads in
4-bit (NF4) for the reported evaluation stack; the merged bf16 weights
need about 6.5 GB RAM on CPU.

## Ethical considerations

The model is trained on scientific text and answers only from provided
retrieved context. It can still state a fact not present in the context
(memory_bleed 1 on HOLD, 1 on PAPER16). It must not be presented as a
source of verified knowledge on its own; the citations are the checkable
part. No personal data was used in training.
