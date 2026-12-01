# Project 8 training data release

Derived from **QASPER** (Dasigi et al., 2021), used under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This derived
data is released under the same license, CC BY 4.0, with attribution to
the QASPER authors.

## Files

| file | rows | SHA-256 (gz) |
|---|---|---|
| `train.jsonl.gz` | 1,444 | `973be0bf2c8cae7f27afa2474a7765b803a3cd148639f4bdd5f23f2f903678a3` |
| `train_f4_2560.jsonl.gz` | 1,318 | `e50b1ca7e7c18932bbbd0f1593cc722f9561952afd23d963adb04fcd0d3584da` |

`manifest.json` records the raw and gzipped SHA-256 of each file.

## What the rows are

Each row is one training example: a QASPER train question with its
retrieved context (top-10 chunks from the question's own paper) and a
target answer. Targets were written by a local teacher model
(`qwen3:8b`, Apache-2.0) given the prompt plus a hint block (the human
answer and supporting chunk ids), then verified against the human
answers (checks V1-V4; teacher pass rate on gold rows 0.558). Case U
rows target the fixed abstention sentence. See `docs/DATA.md` for the
full build record.

`train_f4_2560.jsonl.gz` is the exact file the shipped model trained
on: `train.jsonl` filtered to rows of at most 2,560 tokens (126 rows
dropped; the dropped rows are longer and less often unanswerable — a
documented limitation, see `docs/DATA.md`).

## License

QASPER is © its authors, CC BY 4.0. The derived files in this
directory are likewise CC BY 4.0. The Llama 3.2 base model and the
teacher model carry their own licenses (see `docs/MODEL_CARD.md`).
