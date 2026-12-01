# Operations

Every stage's commands, the long-run protocol, and troubleshooting from
the incidents of this project. All commands run from the repository root
(`A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune`)
unless noted. The conda environment is
`B:\Applications\MiniConda\envs\docmind-ft\python.exe` (Python 3.10.21).

## Environment and access

```powershell
$env:HF_HOME = "B:\p8\hf-cache"
# Secrets live only in .env (git-ignored). Check key names only:
Select-String -Path .env -Pattern '^[A-Za-z_][A-Za-z0-9_]*=' |
  ForEach-Object { ($_.Line -split '=',2)[0] }
git check-ignore -v .env
```

Reproduce the environment from `environment.yml` (conda) or
`requirements-lock.txt` (exact pip freeze; proven in a fresh venv
2026-12-01: install clean, import smoke 19 modules, 305 tests
passed, CUDA available). `requirements.txt` lists direct
dependencies only; `requirements-smoke.txt` is the CI import-smoke
stack (CPU torch). One lock deviation: fsspec 2026.6.0 (the live
interpreter loads 2026.7.0 from user site-packages, which a fresh
resolve rejects alongside datasets 5.0.1).

Never print, log, commit or copy a secret value. Before every commit:
staged-file list, `git ls-files` for `.env*`, and a secret-pattern scan
of the staged diff (expect 0 hits).

## Long-run protocol

Anything longer than 10 minutes runs through the detached runner:

```powershell
powershell -NoProfile -File scripts\run_detached.ps1 `
  -Name <unique> -Script scripts\<job>.ps1 -Args <a> <b> `
  [-TimeoutMinutes <n>] [-DryRun]
```

It creates a one-time Windows scheduled task, runs the job as the
logged-on user, writes output to `reports\logs\<name>.log`, a heartbeat
line every 60 seconds to `reports\logs\<name>.heartbeat.log`, and
`<name>.done` or `<name>.failed`, then removes its own scheduled task in
a `finally` block. The job refuses to start if `<name>.done` already
exists. At the start of every session, list stray tasks:

```powershell
Get-ScheduledTask | Where-Object TaskName -like 'p8-*'
```

Delete any stray with `Unregister-ScheduledTask -TaskName <name>
-Confirm:$false` and write a Note. Never run two GPU jobs at once;
check with `nvidia-smi --query-gpu=memory.used,utilization.gpu
--format=csv`. Never run Ollama and training at the same time.

## Stage commands

### Data

```powershell
# Fetch QASPER (verifies SHA-256, retries 3 times)
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\fetch_qasper.py
# Build chunks, embeddings, retrieval, gold mapping, splits
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\build_train.py
# Held-out fetch (24 PDFs, hash-verified) and verification
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\fetch_heldout.py
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\verify_holdout.py
# Leakage gate
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\check_leakage.py
```

### Training

```powershell
# Main run (detached; 4.88 hours, peak VRAM 6.77 GB)
powershell -NoProfile -File scripts\run_detached.ps1 -Name f4-main `
  -Script scripts\job_f4.ps1 -TimeoutMinutes 720
# Watch: reports\logs\f4-main.heartbeat.log, runs\ft-main\train_loss.csv
```

### Evaluation

```powershell
# Development set (no test guard needed)
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\run_eval.py `
  --model ft-main --split dev --backend hf --adapter runs\ft-main `
  --prompt-file evaluation\baselines\b1_frozen.txt
# Test sets: ONLY through scripts\final_eval.ps1 (sets DOCMIND_FT_ALLOW_TEST=1)
powershell -NoProfile -File scripts\final_eval.ps1
powershell -NoProfile -File scripts\final_eval.ps1 -Compute
# Metrics (refuses test splits unless DOCMIND_FT_ALLOW_TEST=1)
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\compute_metrics.py `
  --split qtest --outputs evaluation\results\ft_main_qtest.jsonl `
  --out evaluation\results\metrics_ft_main_qtest.json
```

### Merge and Ollama

```powershell
# Merge adapter into bf16 (CPU, about 6.5 GB RAM, 46 s)
powershell -NoProfile -File scripts\run_detached.ps1 -Name f6-merge `
  -Script scripts\job_merge.ps1
# Import into Ollama (Ollama is NOT on PATH; use the full path)
& 'C:\Users\ha684\AppData\Local\Programs\Ollama\ollama.exe' create docmind-ft `
  -f deploy\ollama\Modelfile --quantize q8_0
# Smoke: three prompts through http://127.0.0.1:11434/v1/chat/completions
```

### Checks

```powershell
# Pre-commit check (ruff, pytest, vendor, gates schema)
powershell -NoProfile -File scripts\check.ps1
# Verification protocol V (F0 and F2 implemented; F7 added in F7)
powershell -NoProfile -File scripts\verify.ps1 -Milestone F7
# Gates
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\check_gates.py --schema-only
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\check_gates.py --verify-freeze
# README drift test and claims check
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\sync_readme.py --check
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\check_claims.py
```

## Troubleshooting (incidents of this project)

- **BSOD during long GPU training (2026-11-26).** Four blue screens
  (0x0000001e) when VRAM was exhausted and the driver spilled into
  system RAM. Fix: NVIDIA Control Panel, "CUDA - Sysmem Fallback
  Policy" = "Prefer No Sysmem Fallback". After the fix, VRAM exhaustion
  is a clean CUDA out-of-memory error. If a run OOMs, filter the data
  by length (never truncate) and retry.
- **Tunnel wedge.** SSH fails with "Connection closed by UNKNOWN port
  65535" at about 8 s. Check `tailscale status` for a re-registered
  laptop (a `-1` node means a new IP); the proxy wedge self-recovers
  (34 minutes to 5+ hours observed). Wait and retry; do not restart
  Tailscale on the laptop. A laptop that is offline looks identical.
- **Torch resume gate.** `trainer.train(resume_from_checkpoint=...)`
  fails on torch < 2.6 with a `ValueError` about `torch.load`
  (CVE-2025-32434). The installed stack needs torch 2.6.0+cu124 (with
  matching torchvision 0.21.0+cu124 and torchaudio 2.6.0+cu124).
- **Eval OOM in training.** The eval forward pass needs about 8.05 GB
  and does not fit the 8 GB card. Run training with `eval_on_start:
  false` and `--no-final-eval`; evaluate the adapter afterwards.
- **HF ConnectTimeout from cmd.** Environment variables for Python jobs
  must be set in PowerShell (`$env:HF_HUB_OFFLINE = "1"`), not with
  cmd `set` (which does not propagate into the Python process the same
  way in this setup). Use PowerShell for all job launches.
- **pytest teardown PermissionError.** The laptop's temp dir cannot
  always be deleted by the interactive user. Always pass a fresh
  `--basetemp=B:\p8\pytest-tmp-<name>`; never reuse a basetemp dir.
- **Inline PowerShell through SSH loses `$` variables.** Always write
  a script file locally and transfer it with `~/bin/xfer2.sh`, or use
  cmd builtins (findstr/type/dir). Never paste a multi-line PowerShell
  block through SSH stdin.
- **`gh` token not readable from SSH.** The `gh` CLI reads its token
  from the Windows keyring. Run `gh` through a one-shot Session-1
  scheduled task (a .bat that writes output to a file, run with
  `schtasks /Create ... /IT /F`, then `/Run`, read the file, `/Delete`).
- **Flaky save at end of training.** The save sometimes fails fetching
  the base config remotely. The trainer copies `config.json` from the
  local HF snapshot to the output dir before training; if a save still
  fails, the checkpoint is usually still written — check the output dir
  before re-running.
- **Stale claim file.** A hard-killed test run can leave a claim file
  in `evaluation/results/.claims/`. Remove it manually before retrying;
  the file carries pid + time so a stale one is identifiable.
- **Ollama rope metadata (P0-2).** Before `ollama create`, restore the
  top-level `rope_theta` (500000) and `rope_scaling` (llama3, factor 32)
  in the merged `config.json`: transformers 5.x writes them only under
  `rope_parameters`, which Ollama's safetensors importer does not read,
  and the resulting GGUF silently lacks `llama.rope.freq_base` and the
  `rope_freqs.weight` tensor, so long prompts degenerate (HY6 refuted;
  deployment remediation †). After creating, run
  `python scripts/check_deployment.py docmind-ft`; it must print OK.
- **Ollama template.** `ollama create` from merged safetensors can
  produce a raw `TEMPLATE {{.Prompt}}` with no chat template. Set an
  explicit `TEMPLATE` copied from the base model (`ollama show
  --modelfile llama3.2:3b`). Even with the correct template, the
  fine-tuned merged model degenerates on long prompts (HY6 refuted);
  this is a property of the merged-weights to GGUF pipeline, not the
  template.
- **P7 adapter sends `reasoning_effort`, Ollama rejects it (HTTP 400).**
  Put `scripts/openai_shim.py` (stdlib-only proxy, port 11435) between
  the service and Ollama; it strips the field and returns HTTP 200.
