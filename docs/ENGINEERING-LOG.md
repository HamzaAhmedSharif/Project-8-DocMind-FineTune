# Engineering log

Lessons from building this project, by milestone. Each entry records
what was run, what it proved, and the transferable lesson.

## F0/F1 — environment, smoke tests, CI portability

- A QLoRA smoke test (5 steps on Qwen3-0.6B) proved the training path
  end to end before any real training: losses fell, the completion mask
  passed 20/20, peak VRAM 1.65 GB, and a reload generated a
  citation-grounded answer.
- Two CI failures were real portability defects, not flakes: a test
  imported torch, which CI does not install (fixed with
  `pytest.importorskip("torch")`), and a test read a hardcoded Windows
  path outside the repo (fixed by building its fixture in `tmp_path`).
  Lesson: a test may only read files inside the repo or files it builds
  itself.
- Plain `pytest` can fail on Windows when a stale `pytest-of-<user>`
  temp directory from another session is not deletable; the suite now
  defaults to a repo-local `--basetemp` so a fresh clone passes with no
  arguments.

## F3 — trainer mechanics and pacing

- The trainer runs over a pre-tokenized masked dataset
  (`skip_prepare_dataset: True`); TRL 1.12's `SFTConfig` has no
  `warmup_ratio`, so the ratio is translated to `warmup_steps` first.
- `logging_steps` (10) above `max_steps` (5) means no train loss is
  ever logged — a 5-step smoke records only its eval loss. Size the
  logging interval to the run.
- Pacing is length-dependent: ~6 s per micro-step on short sequences,
  ~36 s on long ones, and long sequences OOM the 8 GB card. Five
  optimizer steps at gradient accumulation 16 took ~1h44m, not minutes.
- Checkpoint resume was verified after upgrading torch 2.5.1 → 2.6.0
  (transformers refuses `torch.load` below 2.6, CVE-2025-32434):
  resumed log starts at the next step, final step and LR match the
  pre-kill run. A resumed run saves its adapter in F32 instead of BF16
  — same weights, double the file size.

## F4 — training under an 8 GB ceiling

- VRAM exhaustion on this laptop spilled to system RAM and caused
  kernel bugchecks (0x1e). Setting NVIDIA's "CUDA — Sysmem Fallback
  Policy" to "Prefer No Sysmem Fallback" turned crashes into clean
  `torch.OutOfMemoryError`s. Check `nvidia-smi` free memory before any
  launch; a canary pass does not guarantee the full run fits.
- The 2816-token cutoff failed four times at step 0 before the
  pre-approved 2560 fallback trained cleanly (180/180 steps, 6.77 GB
  peak). Pre-registering the fallback turned a crisis into a config
  change. The cutoff's selection bias was measured later: dropped
  answers averaged 40.7 words vs 35.6 kept.

## F5 — sealed evaluation

- A refuted hypothesis is a result, not a failure to report: HY2's
  interval includes zero, and saying so is the finding.
- The 120B reference does not follow the citation contract, so it is
  not a quality ceiling on coverage — a reference that ignores the
  format cannot set the bar.
- A model can learn "say I don't know" too well: abstention accuracy
  0.636 with over-refusal 0.140 †, above the 0.10 cap.

## F6 — deployment debugging

- Ollama `create` from safetensors does not inherit the chat template;
  the first artifact had a raw-passthrough template. Copy the base
  model's template explicitly and verify with `ollama show --modelfile`.
- Matching `prompt_tokens` between HF and Ollama is necessary but not
  sufficient: after the template matched exactly, the model still
  degenerated on long prompts.
- Quantization level does not fix length-dependent degeneration:
  q4_K_M and q8_0 failed identically. Test a truncated prompt and the
  base model on the same long prompt before changing quantization —
  that isolated the fault to the fine-tuned GGUF.
- Root cause (found in P0-2): transformers 5.x stores RoPE settings
  under `rope_parameters`; Ollama's importer read the old top-level
  keys, found none, and silently wrote a GGUF with default positional
  encoding. Diffing GGUF metadata against the base model exposed the
  two missing pieces. `scripts/check_deployment.py` now guards this.
- Measure per-answer time AND tokens: the broken artifact looked
  slower per answer but faster per token, because it generated 200
  tokens of garbage on every row.
- The P7 service's LLM adapter sends `reasoning_effort`, which Ollama
  rejects; a small localhost proxy (`scripts/openai_shim.py`) strips
  unsupported parameters so the unchanged service can run locally.
- A merged bf16 3B model (~6.8 GB) cannot generate on long prompts on
  an 8 GB card; verify merges on CPU or a bigger GPU before blaming
  the conversion.

## Post-hoc — measurement integrity

- A vendored refusal regex counted any negation phrase anywhere in an
  output as an abstention, inflating the baselines' abstention metrics
  (B0's 0.409 was entirely phantom). Failing tests first, a committed
  corrected rule, then recomputation from sealed outputs — in that
  order — kept the correction honest and HY3 refuted.
- The same scorer bug reached two earlier projects' headline claims;
  screening them programmatically (rather than trusting the original
  counts) is what made the correction credible.
- Service-path evaluation found that the P7 service's hosted-provider
  pacing (a token bucket sized for a free-tier API) 503s local-model
  requests whose repair loop needs two calls. The fix was
  configuration, not code: lift the pacing for local deployment and
  document it.
