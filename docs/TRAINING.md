# Training

## Configuration

Base model: `meta-llama/Llama-3.2-3B-Instruct`, revision
`0cb88a4f764b7a12671c53f0838cd831a0843b95`. Seed 20261207.
Method: QLoRA — base in 4-bit NF4 with double quantization and bf16
compute; LoRA r=16, alpha=32, dropout 0.05, bias none, task CAUSAL_LM,
targets q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj.
Attention `sdpa`; gradient checkpointing on; paged 8-bit AdamW; loss on
completion tokens only (TRL conversational prompt-completion data).
Full configuration: `configs/train_main.yaml`.

Training hyperparameters: 2 epochs, learning rate 0.0002, cosine schedule,
warmup ratio 0.03 (translated to warmup_steps 5, because TRL 1.12 has no
warmup_ratio), weight decay 0.0, per-device batch 1, gradient accumulation
16 (effective batch 16), max_length 3072 (data pre-filtered to 2560),
bf16, packing off, logging_steps 1, eval_steps 100, save_steps 2,
save_total_limit 3, load_best_model_at_end false.

Environment: `B:\Applications\MiniConda\envs\docmind-ft\python.exe`
(Python 3.10.21), torch 2.6.0+cu124, transformers 5.16.1, trl 1.12.0,
peft 0.20.0, bitsandbytes 0.50.2, accelerate 1.14.0, datasets 5.0.1.

## Data sizes

| File | Rows | Notes |
|---|---|---|
| `data/train.jsonl` | 1,444 | Distilled targets; 1,173 case A + 271 case U; abstention share 0.189; I2 valid 0.990 † |
| `data/train_f4_2816.jsonl` | 1,423 | 2560-token cutoff was not used; 2816 cutoff tried first, 21 rows dropped |
| `data/train_f4_2560.jsonl` | 1,318 | The file actually trained on; 126 rows dropped by the 2560 filter |
| `data/train_nodistill.jsonl` | 1,444 | Option A (human-answer) targets; model never trained |
| `data/train_data25.jsonl` | 362 | Random 25% of train.jsonl; model never trained |
| `data/dev_loss.jsonl` | 201 | Dev-loss set; I2 1.000; abstention share 0.090 |

† I2 length exception: 14 rows are verbatim human targets with 4-6
sentences, kept under an authorized length exception. See
`evaluation/post_hoc_changes.json`.

## Sizing decision

The F3 pace audit measured, at GA 1: median rows (~2,327 tokens) 9.7
s/micro-step (peak VRAM 6.19 GB), short rows (~1,300 tokens) 6.2
s/micro-step (peak VRAM 4.91 GB), long rows (~2,960 tokens) 36
s/micro-step with shared-memory spill. The full-set smoke pace
(~56 s/micro-step) came from the long rows. At the measured pace, 2
epochs at GA 16 is 180 steps, about 6.4 to 8.0 hours; no GA reduction
was needed. The long rows (2,917-3,041 tokens) genuinely do not fit the
8 GB card for training, so the max_length filter (filter, never
truncate) was applied: 2816 first (canary passed), then 2560 after the
2816 set failed four times.

## Main run (F4, attempt 5)

Command (via `scripts/run_detached.ps1`, job `p8-f4-main`):

```powershell
B:\Applications\MiniConda\envs\docmind-ft\python.exe -m docmind_ft.train `
  --config configs\train_main.yaml --max-steps 180 `
  --output-dir runs\ft-main --data data\train_f4_2560.jsonl --no-final-eval
```

Result: 180 of 180 steps, exit 0, wall time 4.88 hours (19:13 to 00:06),
final train loss 0.299 (first loss 1.043), peak VRAM 6.77 GB.
Adapter: `runs/ft-main/adapter_model.safetensors`, 48,680,136 bytes (BF16).
Checkpoints 176, 178, 180 kept. Training-health gates: TH1 ratio 0.463
(threshold <= 0.70, PASS), TH3 0 NaN (PASS), TH4 6.77 GB (threshold
<= 7.6 GB, PASS). TH2 was not measured: dev-loss evaluation was disabled
in F4 to fit the 8 GB card (eval_on_start false, --no-final-eval), so no
dev-loss curve exists for the main run.

Loss curve (from `runs/ft-main/train_loss.csv`, 180 rows): the mean over
the first 5% of steps is 0.905, over the last 10% is 0.419 (ratio 0.463).
The loss falls steadily with the usual step-to-step noise; no divergence
or NaN.

## Attempts 1-4 (failed, on the 2816 set)

- **Attempt 1**: died at step 0 (65 s) with a CUDA out-of-memory in the
  eval_on_start evaluation's first forward pass (tried to allocate
  716.00 MiB; 290.00 MiB free). The eval forward pass holds all
  activations and needs about 8.05 GB versus the card's 8.00 GB.
- **Attempt 2**: same OOM with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  (byte-identical numbers) — not fragmentation, a hard limit.
- **Attempt 3**: `--no-final-eval` disabled the eval data but not the
  eval trigger (`eval_on_start: true` still called `_evaluate`), so it
  failed with `ValueError: Trainer: evaluation requires an eval_dataset`.
- **Attempt 4**: `eval_on_start: false` fixed the trigger, but the first
  training step OOM'd (tried 696.00 MiB; 170.00 MiB free; 6.05 GiB
  allocated). The longest 2816 rows do not fit for full training.
- **Fallback**: the 2560 set (1,318 rows) passed its canary (6 of 6
  steps, peak VRAM 6.72 GB) and attempt 5 trained to completion.
  The filter's selection bias is measured in `docs/DATA.md`: dropped
  answers average 40.7 words against 35.6 kept (+14.2%), and
  answerable rows were dropped at 9.4% against 5.9% unanswerable.

## Selection

Only FT-main was trained. The ablations (FT-nodistill, FT-r64,
FT-data25) were cut per the script's cut order (section 14.2, item 3:
cut FT-r64 and FT-data25; FT-nodistill was not trained either, because
the GPU budget went to the main run and its retries). FT-main is the
final model by default; there was no selection among multiple trained
models. The distillation and data-size comparisons are recorded as
unavailable, not estimated (see docs/EVALUATION.md, section (e)).

## F3 pipeline tests (before F4)

- **F3.3 learning test**: 8 examples, 64 steps; first-4 loss mean 1.820,
  last-8 loss mean 0.000582; greedy exact match 8 of 8 in a fresh
  process. PASS.
- **F3.4 resume test**: trained 12 steps, resumed from checkpoint-4 at
  step 5; LR at step 5 after resume 0.00015, identical to pre-kill;
  final global_step 12. PASS. (Required torch 2.6.0+cu124; the
  torch.load security gate in transformers 5.16.1 refuses resume on
  torch < 2.6.)
- **F3.2 probes**: median 9.7, short 6.2, long 36 s/micro-step (above).

## Failures and fixes

- **BSODs (2026-11-26)**: four blue screens (0x0000001e,
  KMODE_EXCEPTION_NOT_HANDLED) during long-probe attempts, all with the
  same faulting offset. Cause: the GPU driver faulted when VRAM was
  exhausted and the driver spilled GPU memory into system RAM. Fix:
  NVIDIA Control Panel "CUDA - Sysmem Fallback Policy" set to "Prefer
  No Sysmem Fallback", converting VRAM exhaustion into a clean CUDA
  out-of-memory error. Verified by a clean OOM (no BSOD) on the next
  long-probe re-run. See `docs/OPERATIONS.md`.
- **Eval OOM (F4 attempts 1-2)**: the eval forward pass does not fit
  8 GB. Fix: disable evals for the training run (`eval_on_start: false`,
  `--no-final-eval`); evaluate the adapter afterwards in F5.
- **Torch resume gate (F3.4)**: transformers 5.16.1 refuses
  `trainer.train(resume_from_checkpoint=...)` on torch < 2.6
  (CVE-2025-32434). Fix: upgrade torch to 2.6.0+cu124 (and torchvision
  0.21.0+cu124, torchaudio 2.6.0+cu124 for ABI compatibility). The
  upgrade does not change model quality; it unblocks resume.
- **Flaky save**: probe saves sometimes failed fetching the base config
  remotely. Fix: copy `config.json` from the local HF snapshot to the
  output dir before `trainer.train()`.
