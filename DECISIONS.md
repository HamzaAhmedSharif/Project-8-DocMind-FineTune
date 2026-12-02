# Project 8 — DocMind FineTune: decisions

Append-only record. Entries are never rewritten; a superseding entry is
added with its date.

How to read this file: milestones run F0 to F7 in order; "Note:" entries
record post-hoc corrections and measurements. The ten decisions that
matter most:

1. Pre-register six hypotheses with numeric gates before training (F2).
2. Freeze gates, splits, and contexts at F2.7; later edits are Class C.
3. One-shot sealed test discipline: each test set evaluated once per model.
4. Train on hint-verified teacher targets, audited for label noise (F1, P1).
5. Fall back from the 2816-token cutoff to 2560 after four OOM failures (F4).
6. Report HY2/HY3/HY4/HY6 as refuted, with intervals (F5/F6).
7. Correct the abstention scorer post-hoc, originals preserved (P0-1).
8. Fix the GGUF RoPE metadata defect; HY6 stays refuted as filed (P0-2).
9. Commit sealed evidence gzipped; hash-only what cannot be redistributed (P0-5).
10. Evaluate the fine-tune through the unchanged P7 service (F6.4).

## F0 - Repository, environment, runner, vendored Project 7 pieces (2026-11-14)

### Decision: Task — citation-grounded, query-focused answering with calibrated abstention
- Context: the roadmap named "query rewriting or domain summarization inside the RAG pipeline"; this is the second, read as query-focused summarization of retrieved scientific text — the generator step of DocMind. Project 7 measured where its answer quality was lost (generator-side grounding and refusal behaviour, plus retrieval rank for three facts) and that its capacity is provider-bound; public data with human evidence annotations exists (QASPER); the metrics are rule-based.
- Chosen: train the generator step: citation-grounded, query-focused answering over retrieved evidence, with calibrated abstention. Evidence: script 3.1 decision 1; P7 retrieval 23–24/26 facts (P7.3 close-out, 2026-11-13/14).
- Rejected: query rewriting (retrieval already reaches ~90% on well-formed single-turn questions, so a rewriter has almost no headroom; honest testing needs conversational data and a multi-turn feature DocMind does not have — stays Tier 3); free summarization (no objective ground truth, no pre-registered metric that is not an LLM judge).
- Tradeoff accepted: the task is narrower than the roadmap's wording; query rewriting is deferred to Tier 3.
- Would revisit if: the evaluation design is shown flawed after the freeze (script 14(c)).

### Decision: Base model — meta-llama/Llama-3.2-3B-Instruct, with a ladder
- Context: the roadmap's primary model; Llama access (H3) is unconfirmed at F0.
- Chosen: `meta-llama/Llama-3.2-3B-Instruct`. Ladder if Llama access, license acceptance or the smoke test fails: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0), then `microsoft/Phi-4-mini-instruct` (MIT). Evidence: script 3.1 decision 2, 3.15. Llama's license requires the published adapter's name to start with "Llama", a "Built with Llama" notice and the license text.
- Rejected: starting on the ladder without testing Llama access (the roadmap's primary is Llama).
- Tradeoff accepted: F0 proceeds PENDING-H3; the base-model smoke (F0.3 step 5) is deferred until H3 resolves.
- Would revisit if: H3 confirms no Llama access (move to the ladder rung by rung).

### Decision: Data — QASPER (CC BY 4.0) with a local teacher
- Context: human-annotated evidence and answers make correctness verifiable without an LLM judge.
- Chosen: QASPER (CC BY 4.0). Teacher outputs come from the local `qwen3:8b` (Apache-2.0), filtered against the human answers; the Groq provider is never used for training data. Evidence: script 3.1 decision 3.
- Rejected: Groq as teacher (daily token limit makes it infeasible: ~80 answers/day, budget shared with the live demo); an LLM judge (self-grading, avoided across Hamza's projects).
- Tradeoff accepted: a local 8B teacher is weaker than a provider model; the F1.3 pilot decides distilled vs Option A targets.
- Would revisit if: the F1.3 pilot fails both the pass-rate and rubric gates (falls back to Option A targets, same data).

### Decision: Three test sets with different jobs
- Context: no single set covers statistical power, unseen-data honesty, and continuity with Projects 6–7.
- Chosen: QASPER test subset (statistical power, in-distribution); the held-out set authored for this project on post-cutoff papers (the only set a model cannot have seen; also the Project 9 anchor); the 16 Transformer-paper questions (continuity; famous-paper confound). Headline claims rest on the held-out set and the QASPER subset together, never on the Transformer questions alone. Evidence: script 3.1 decision 4.
- Rejected: a single test set (each job needs its own set); headline claims on the Transformer questions alone (famous-paper confound).
- Tradeoff accepted: three sets to build and guard under the one-shot rule (gate I7).
- Would revisit if: never after the F2.7 freeze (hypotheses and thresholds cannot change post-freeze).

### Decision: Comparator is a best-effort prompting baseline (B1), not a straw man
- Context: a fine-tuning result that beats only a naive prompt proves little.
- Chosen: B1 gets up to three prompt iterations tuned on the development set. Evidence: script 3.1 decision 5.
- Rejected: a naive-prompt baseline (proves little); unlimited B1 iteration (overfits the dev set).
- Tradeoff accepted: B1 tuning costs provider budget (capped in the 150-request budget).
- Would revisit if: never after the freeze.

### Decision: Everything runs locally at zero cost (RTX 4060, 8 GB)
- Context: the laptop GPU is an RTX 4060 Laptop, 8,188 MiB total, 7,956 MiB free at F0.1; zero API cost is a project rule.
- Chosen: native Windows compute path (conda env `docmind-ft`, Python 3.12). Ladder if the local path fails: WSL2, then Kaggle (needs phone verification, Class C), then Colab free. Evidence: script 3.1 decision 6; F0.1 inventory 2026-11-14 (GPU RTX 4060 Laptop, driver 610.88, CUDA UMD 13.3, 8,188 MiB; B: 168.5 GB free).
- Rejected: cloud-first (cost; the laptop card fits QLoRA 3B at 4-bit).
- Tradeoff accepted: 8 GB VRAM constrains batch size and sequence length (fallbacks in script 3.13, in order).
- Would revisit if: the native path fails after three fix attempts per step (script F0.3 step 6 → WSL2).

### Decision: Integration without changing Project 7
- Context: Project 7 is frozen and closed.
- Chosen: merge, quantize, import into Ollama, and point the unchanged service at Ollama's OpenAI-compatible endpoint. Evidence: script 3.1 decision 7.
- Rejected: modifying the service (P7 frozen); a new serving stack (unnecessary surface).
- Tradeoff accepted: the adapter must serve through Ollama's constraints (GGUF quantization).
- Would revisit if: Ollama cannot serve the merged model (F6 decision).

### Decision: Pre-registration and one-shot testing enforced by files and code
- Context: one agent builds and verifies (script 0), so the discipline must live in files and code, not in a second agent.
- Chosen: hypotheses, thresholds, metrics, splits and statistical procedures committed before any model is trained (3.11, F2.7 gate freeze); test sets touched once per model (gate I7, enforced by `generate.py` refusing without `DOCMIND_FT_ALLOW_TEST=1` and an unused ledger line). Evidence: script 3.1 decision 8, 1.4, 3.11.
- Rejected: relying on operator discipline alone.
- Tradeoff accepted: any post-freeze change to a hypothesis or threshold is forbidden; only integrity-gate procedures can change, and only for a demonstrated test defect.
- Would revisit if: never (the freeze is the point).

### Decision: Project 7 pin — b0d1f0fbc7eae71ebd3aa4029bde90f5364b1296
- Context: F0.2 pins the last pushed commit of P7 main whose CI run is green. The script's a4911c4 was superseded by the P7.3 close-out.
- Chosen: `b0d1f0fbc7eae71ebd3aa4029bde90f5364b1296` (main in sync with origin/main; CI green: workflow `ci` success + `release-smoke` success, 2026-11-14T03:10:15Z / 03:13:42Z). Evidence: GitHub API `GET /repos/HamzaAhmedSharif/Project-7-DocMind-Service/actions/runs?branch=main`, read 2026-11-14. The P7 checkout's only uncommitted items are untracked files (`.opencode/`, `AGENTS.md`, `evaluation/results/retrieval-local.json`, `retrieval-p73-local.json`, `graphify-out/`) — ignored per script.
- Rejected: a4911c4 (not the last green head).
- Tradeoff accepted: none.
- Would revisit if: never (the pin is immutable; P7 is closed).

### Decision: Sol executes F0 directly (manager clarification, 1.3)
- Context: script section 0 designates one agent to build and verify; the operating manual section 6 assigns environment/access work to Sol. F0 is environment, access and scaffolding, not bounded feature implementation.
- Chosen: Sol executes F0 directly. OpenCode + Ponytail apply from F1 implementation steps. Evidence: script section 0; project operating manual section 6.
- Rejected: delegating F0 to OpenCode (no token saving on env/access work; the split rule below reserves OpenCode for bounded mechanical code-writing).
- Tradeoff accepted: none.
- Would revisit if: n/a (F0-scoped).

### Decision: OpenCode/Sol split rule for P8 (Hamza, 2026-11-14)
- Context: Hamza's own words, 2026-11-14 ~19:56: use OpenCode only for tasks where it is better AND saves Sol tokens without making the project more difficult; Sol decides the split per step.
- Chosen: OpenCode — bounded mechanical code-writing with a clear spec and verifiable output (e.g. F1 data code, F2 harness/metrics), one step at a time, Sol verifies before the next step. Sol — environment/GPU ops, measurement, verification protocol V, decisions, debugging, and anything OpenCode fails at structurally (M7 fall-back rule: no retry burn). F0 itself stays Sol-direct. Evidence: Hamza 2026-11-14 ~19:56, relayed by the parent agent.
- Rejected: defaulting all implementation to OpenCode (token cost without benefit on ops/measurement work); defaulting everything to Sol (wastes Sol tokens on mechanical code-writing OpenCode does well).
- Tradeoff accepted: Sol judges the split per step; a wrong call costs a step, not a milestone (verify-before-next-step).
- Would revisit if: the split proves slower or costlier on a milestone (record the outcome, adjust the rule).

### Decision: Detached runner uses the windowless launcher pattern (1.3 deviation)
- Context: plain Task Scheduler powershell.exe actions surface visible Windows Terminal windows on this laptop despite `-WindowStyle Hidden` (five accumulated windows, 2026-11-01).
- Chosen: the scheduled task runs wscript.exe on a generated .vbs launcher; the launcher starts the job via WMI `Win32_Process.Create` with a `Win32_ProcessStartup` object set to SW_HIDE. Evidence: AGENTS.md lesson 2026-11-01; F0.4 test 2026-11-14: 0 visible PowerShell windows (3 powershell processes, all MainWindowHandle 0).
- Rejected: plain scheduled-task powershell action (visible windows); `-WindowStyle Hidden` (proven to fail on this laptop).
- Tradeoff accepted: the task's lifetime decouples from the job's (wscript exits immediately) — see the no-trigger Note below.
- Would revisit if: the laptop's terminal delegation changes (re-test with one dummy job).

### Decision: Tsinghua PyPI mirror for installs (Class B)
- Context: PyPI runs ~6 MB/min from the laptop; the Tsinghua mirror finished a large install in ~35 s reusing the uv cache (2026-11-09).
- Chosen: `--index-url https://pypi.tuna.tsinghua.edu.cn/simple/` for pip installs in F0.3. Evidence: AGENTS.md lesson 2026-11-09; F0.3 full-stack install completed 2026-11-14 in ~12 min.
- Rejected: pypi.org direct (too slow for a multi-GB stack).
- Tradeoff accepted: the mirror may lag PyPI; its torch listing carries only the CPU wheel (see the torch Note).
- Would revisit if: the mirror is stale or unreachable for a needed package.

### Decision: Vendor list extended to 10 files (1.3)
- Context: the 7 files in script 3.12 cannot be imported standalone.
- Chosen: vendor 10 files — the script's 7 plus `docmind_service/domain.py`, `config.py`, `metrics.py`. Evidence: import analysis at the pin, 2026-11-14 (GitHub raw at b0d1f0f): `query.py` imports domain/guardrails/metrics; `guardrails.py` imports domain; `llm.py` imports openai + config/domain/metrics; `ingest.py` imports pypdf + chunking; `metrics.py` imports prometheus_client + `docmind_service.guardrails`; `domain.py` imports numpy; `config.py` imports pydantic/pydantic-settings. `chunking.py`, `scoring.py`, `ledger.py` are stdlib-only.
- Rejected: vendoring only the 7 (imports fail); editing vendored files to remove imports (breaks the byte-exact rule).
- Tradeoff accepted: three more files to keep byte-exact; `pydantic`, `pydantic-settings`, `prometheus_client` added to the env (transitive deps of the vendored modules).
- Would revisit if: never (provenance is fixed at the pin).

### Decision: vendor/__init__.py installs a sys.modules alias "docmind_service"
- Context: vendored files import each other as `docmind_service.<name>`; byte-exact copies cannot be edited.
- Chosen: `docmind_ft/vendor/__init__.py` installs a `sys.modules` alias `"docmind_service"` → the vendor package. Import rule (documented in the file): service modules as `docmind_service.<name>` after importing `docmind_ft.vendor` once; `scoring`/`ledger` as `docmind_ft.vendor.<name>`; never import the same file under both names (distinct module objects would break dataclass identity). Evidence: import analysis 2026-11-14; F0.6 pytest (`tests/test_vendor.py` passes).
- Rejected: editing vendored imports (breaks byte-exactness); copying the package as a top-level `docmind_service` (name collision with a P7 checkout on sys.path).
- Tradeoff accepted: import order is load-bearing in test files (ruff I001 noqa on `tests/test_vendor.py`, documented in the file).
- Would revisit if: n/a.

### Decision (1.3 deviation): docmind-ft created by cloning llm_finetune, not a fresh install
- Context: F0.3 built a fresh Python 3.12 env and installed the full stack, including a CUDA torch wheel downloaded from the Aliyun mirror with a curl resume loop (download completed 21:16, sha256 verified; CUDA verified: torch 2.14.1+cu130, cuda_available True, bf16 True, matmul on cuda:0; bitsandbytes SUCCESS). The ungated smoke test was running on that env when Hamza redirected (2026-11-14 ~21:36): the laptop's existing `llm_finetune` env already holds the full fine-tuning stack, verified live (Python 3.10.21, torch 2.5.1+cu121, transformers 5.16.1, trl 1.12.0, peft 0.20.0, bitsandbytes 0.50.2, accelerate 1.14.0, datasets 5.0.1, huggingface_hub 1.29.0, numpy 2.2.6, psutil 7.2.2, PyYAML 6.0.3, tqdm 4.70.0; env dir 5.03 GB; B: 162.8 GB free).
- Chosen (Hamza's direction): stop the fresh-env work; remove the fresh docmind-ft env; `conda create --clone llm_finetune -p B:\Applications\MiniConda\envs\docmind-ft`; install only the missing small packages (fastembed, pypdf, openai, pytest, ruff). The clone keeps the docmind-ft name, so all script commands work unchanged, and keeps isolation (the original llm_finetune env is untouched). Rationale: the full stack is already present and proven (Hamza's earlier fine-tuning env); cloning skips the multi-GB torch download that had stalled the fresh path.
- Tradeoff accepted: Python 3.10.21 vs the script's 3.12/3.11, and older library versions (torch 2.5.1+cu121, transformers 5.16.1, trl 1.12.0). The F0.3 smoke test is the acceptance check: if it passes on the clone, 3.10 is acceptable for P8; if a 3.10-specific failure appears, fall back to the script's fresh 3.12 install path (whose torch download + install are already proven - see the torch entry below and reports/F0.md).
- Rejected: continuing the fresh 3.12 env (already complete and verified, but Hamza directed the clone; the fresh path remains the documented fallback).
- Would revisit if: the smoke test fails on a 3.10-specific issue, or a later milestone needs a feature the older stack lacks.

### Decision: torch 2.14.1+cu130 (not 2.15.0), wheel via Aliyun mirror + curl resume
- Status: this entry documents the FRESH env's torch (proven working 2026-11-14). The fresh env was replaced by the llm_finetune clone per the deviation above; this entry stands as the proven fallback path (the wheel file remains at `B:\p8\wheels\`).
- Context: PyPI's Windows torch wheels are CPU-only (2.11.0/2.14.1/2.15.0 wheels are all ~115–127 MB per Content-Length; the Tsinghua mirror serves the same). No PyTorch wheel index carries a 2.15.0 CUDA build. Large downloads from `download.pytorch.org` and the Aliyun mirror are reset partway by the laptop's network (curl: 96.8 MB at 2.67 MB/s, then "Connection was reset"; pip stalled with 0 bytes written for 25 min on the PyTorch CDN).
- Chosen: `torch==2.14.1+cu130`. The wheel (1,990,608,063 bytes, sha256 `0a09031e93632d14ef49553acd6211ece3ae9cdc0969a369b8c24e3cc4d15be9` from the PyTorch index) is downloaded from the Aliyun PyTorch wheel mirror (`https://mirrors.aliyun.com/pytorch-wheels/cu130/`) with a `curl -C -` resume loop (detached job, size + sha256 verified, exit 0 only on a match); the nvidia dependencies come from the Tsinghua PyPI index at `pip install` time. Evidence: `pip index versions torch` 2026-11-14 — cu128 tops at 2.11.0+cu128, cu129 at 2.9.0+cu129, cu130 at 2.14.1+cu130, no cu131 index; F0.3 fix attempts 1–5 (1: Tsinghua exact pin → +cpu; 2: cu128 index → no 2.15.0 build; 3: cu130 pip install → download stalled, CDN reset verified by curl; 4: Aliyun find-links pip → stalled the same way; 5: curl resume loop → working, ~1.7 MB/s).
- Rejected: torch 2.15.0+cpu (no CUDA — QLoRA impossible); torch 2.11.0+cu128 (older than 2.14.1); the conda pytorch channel (Tsinghua mirror tops at 2.5.1, too old for transformers 5.23 / trl 1.18); the pypi.org CUDA wheel (does not exist — PyPI wheels are CPU-only); VM download + transfer (the laptop cannot reach the VM's Tailscale IP directly; the SSH proxy is the only path).
- Tradeoff accepted: one minor version behind the PyPI latest; transformers 5.23.0 / trl 1.18.0 compatibility is verified by the F0 smoke test, not assumed; the wheel download is a resume loop, not a single pip install (documented in `reports/F0.md`).
- Would revisit if: a torch 2.15 CUDA build appears on an accessible index AND a measured incompatibility forces it.

### Decision: Smoke model — Qwen/Qwen3-0.6B (ungated); Llama smoke deferred PENDING-H3
- Context: H3 (Llama access) is unconfirmed; F0.3 step 4 uses the ungated smoke; step 5 (base-model smoke) is skipped on that basis — the script allows F0 to finish with the ungated smoke.
- Chosen: `scripts/smoke_qlora.py` defaults to `Qwen/Qwen3-0.6B`, 5 steps, 4-bit QLoRA, with an I3 loss-mask prototype on the processed dataset (dataloader-batch fallback). The Llama access test in F0.5 runs only if a token exists; no Llama download is attempted without access. Evidence: smoke-f0d (clone env, 2026-11-15 00:15-00:18, exit 0):
  `SMOKE_OK model=Qwen/Qwen3-0.6B steps=5 mask=PASS peak_vram_gb=1.65
  elapsed_s=157`. Train losses [1.7224, 0.6086, 0.0587, 0.0128, 0.0052]
  over 5 steps (train_runtime 16.1 s); trainable parameters 10,092,544;
  peak VRAM 1.65 GB; adapter saved to `B:\p8\runs\f0-smoke`; reload
  generation `'<think>\n\n</think>\n\nThe paper uses dense retrieval. [c1]'`.
  I3 mask prototype PASS: all 20 examples ok, prompt fully masked
  (66/66, 68/68, 69/69, 73/73 per question), completion 100% trained.
  The smoke-f0c run (2026-11-14 22:38-22:42) trained identically but
  reported mask=FAIL: the check passed a BatchEncoding to
  `check_completion_mask` because transformers 5.x
  `apply_chat_template(tokenize=True)` returns a BatchEncoding, not a
  list of ids (len 2 = number of keys). TRL's masking was correct all
  along (labels: 67x -100 then the completion ids, confirmed by the
  diag-mask3 token-level dump); the fix extracts `["input_ids"]` in
  `mask_test_on_dataset`. Python 3.10.21 is therefore ACCEPTED for P8
  (the clone deviation's acceptance check passes).
- Rejected: attempting a Llama download without access (script forbids it); skipping the smoke (the smoke decides the compute path).
- Tradeoff accepted: the Llama-specific smoke (step 5) is deferred until H3 resolves.
- Would revisit if: H3 confirms Llama access (run step 5 then).

### Note: P7 main moved after the pin — the pin stands
- Symptom: P7's main moved after F0 pinned b0d1f0f (owner-authorized polish pass: commits c33c9f1, a2edae8 lockfile regen, a8d4db8 Dependabot; v1.0.0 RELEASED 2026-11-14, tag → 1ed8f06, head 1ed8f06).
- Cause: Hamza authorized a presentation-polish pass in the P7 chat after F0 started; it is docs/presentation, not a re-measurement.
- Fix: none — the pin stands. b0d1f0f is a valid green head (CI green at pin time) and vendoring is hash-pinned to it (`check_vendor.py` verifies every file against the pin's blobs). Do not chase the moving head and do not re-pin after vendoring. Evidence: parent-agent heads-up 2026-11-14 ~20:47; vendor check PASSED at b0d1f0f.
- Lesson: pin once, at the F0.2 rule's green head; later upstream movement is not a reason to re-pin.
- Symptom: the script's F6.4 section predates the P7.3 close-out.
- Cause: the script was written before P7.3's A4/B4 runs (2026-11-13/14).
- Fix: at F6.4, compare against A4 23/26, B4 24/26, ceiling 26/26 (P7.3 close-out), not the script's older numbers. Evidence: P7 close-out docs at b0d1f0f (`docs/EVALUATION.md`).
- Lesson: cross-check script numbers against the P7 close-out before using them.

### Note: vendored ledger.py default LEDGER_PATH resolves to docmind_ft/reports/ in P8
- Symptom: `ledger.py`'s default path is relative to its package root; in P8 that is `docmind_ft/reports/` (vs the repo root in P7).
- Cause: the vendored module's `__file__`-relative default.
- Fix: P8 callers pass `path=` explicitly. Evidence: F0.6 ledger test uses an explicit tmp path.
- Lesson: check vendored defaults against the new layout.

### Note: vendored ledger.py needs datetime.UTC — shimmed for Python 3.10
- Symptom: `check.ps1` failed at pytest on the clone env (2026-11-15):
  `ImportError: cannot import name 'UTC' from 'datetime'` —
  vendored `ledger.py` does `from datetime import UTC, datetime`, and
  `datetime.UTC` exists only from Python 3.11. The clone env is 3.10.21.
- Cause: P7 targets 3.11+; the P8 clone env is 3.10. A repo-wide grep
  found no other 3.11+ markers (`Self`, `ExceptionGroup`, `tomllib`,
  `StrEnum`, `TaskGroup`); `UTC` in ledger.py is the only one.
- Fix: `docmind_ft/vendor/__init__.py` (our file, not vendored) sets
  `datetime.UTC = datetime.timezone.utc` when the attribute is missing
  — the identical object `UTC` aliases in 3.11+. The package `__init__`
  always runs before any vendored submodule import, so the shim is in
  place before ledger.py's `from datetime import UTC` executes. The
  vendored files stay byte-exact.
- Lesson: a Python version step down needs a stdlib-compat grep over
  vendored code, not just the package versions.

### Note: is_abstention(NO_EVIDENCE_ANSWER) is False
- Symptom: the vendored abstention rule does not match the service's own abstention sentence ("could not find" matches no pattern).
- Cause: the rule's patterns do not cover that phrasing. Evidence: verified by running the vendored scorer on the VM, 2026-11-14.
- Fix: none — P8's abstain_acc checks the exact sentence OR the rule (script 3.8), so the design is already robust. A test records this behaviour, not a fix.
- Lesson: verify vendored helpers against the service's own outputs, not just their docstrings.

### Note: PROMPT_VERSION is p7-v3 at the pin
- Symptom: vendored `guardrails.py` sets `PROMPT_VERSION = "p7-v3"`; the file's own comment documents the p7-v3 vs p7-v2 difference (a COMPLETENESS instruction added below the unchanged RULES hardening text — "the only prompt change").
- Cause: n/a (record only).
- Fix: none. Evidence: `git log -S p7-v3` in P7 → commit `806954b` ("P7.2: quote-anchored citation repair + prompt p7-v3 completeness instruction"); `git show 806954b -- docmind_service/guardrails.py` confirms: PROMPT_VERSION p7-v2→p7-v3, RULES hardening text and `sanitize_context` unchanged, COMPLETENESS block added ("Answer every part of the question..."), `build_prompt_v2` renamed to `build_prompt_v3` with a compatibility alias. Verified 2026-11-14.
- Lesson: n/a.

### Note: Runner double-start (F0.4) — time trigger removed, mutex added
- Symptom: the first f0-test run fired twice (heartbeat "start" at 20:16:41 and 20:18:40); two concurrent dummy jobs; the log mixed both children's output.
- Cause: wscript.exe exits as soon as the WMI Create call returns, so the scheduler saw the task as Ready again within a second and the +2 min trigger fired a second wrapper instance. `MultipleInstances IgnoreNew` cannot dedupe a task that never appears Running.
- Fix: the task is registered with NO trigger; `run_detached.ps1` starts it with `Start-ScheduledTask` and waits up to 60 s for the wrapper's heartbeat "start" line (throws and removes the task on failure). The wrapper also claims a named mutex (`p8-job-<Name>`) and exits silently if another instance holds it. Evidence: f0-test2 re-test 2026-11-14 — a single "start" line, no second instance.
- Lesson: with a fire-and-forget launcher, the scheduler's instance policy is blind — dedupe in the wrapper, not the task.

### Note: Runner ExitCode empty (F0.4) — .NET Process.Start
- Symptom: f0-test wrote `.failed` with `exit_code=` (empty) for a job that exited 0.
- Cause: `Start-Process -PassThru` `.ExitCode` reads empty in this host (TOOLS.md, 2026-10-20).
- Fix: the wrapper launches the job with raw .NET `[Diagnostics.Process]::Start` (`cmd.exe /c`, whose redirection writes stdout/stderr straight to the log files — no pipe buffer to fill) and reads `.ExitCode` from the .NET Process object. Evidence: f0-test3 re-test 2026-11-14 — `.done` with `exit_code=0`; f0-fail wrote `.failed` with `exit_code=1`.
- Lesson: apply the TOOLS.md quirks list when writing new launch code — do not re-learn it.

### Note: Unregister-ScheduledTask failed from the wrapper (F0.4) — elevation split, fixed with COM + SDDL
- Symptom: `p8-f0-test` survived both wrapper instances (still Ready after both ended at 20:21:40); f0-test2/f0-fail heartbeats logged `unregister: cmdlet failed: Access is denied.; schtasks exit=1`.
- Cause: the SSH session runs ELEVATED (high integrity, Administrators enabled); a task created by the elevated token gets a DACL of user:(R) + Administrators:(F) (icacls on `C:\Windows\System32\Tasks\p8-f0-test2`, 2026-11-14). The wrapper runs as the same user (same SID `S-1-5-21-527483915-428460999-916734862-1001`, owner `HAMZAAHMEDSHARI\HAMZA AHMED SHARIF`) but with a FILTERED token (UAC, InteractiveToken logon), so it has only read access to the task and deletion is denied. Evidence: whoami / Export-ScheduledTask / icacls comparison, 2026-11-14.
- Fix: registration now goes through the Task Scheduler COM API with an explicit SDDL granting the user full control (`D:(A;;GA;;;SID)(A;;GA;;;SY)(A;;GA;;;BA)`); the finally block still tries the cmdlet, falls back to `schtasks.exe /Delete /F`, and logs the outcome. COM property names differ from the cmdlet's (`DisallowStartIfOnBatteries`/`StopIfGoingOnBatteries`, set false). Evidence: f0-test3 re-test 2026-11-14 — heartbeat `unregister: ok`, task gone (schtasks query + task file both absent).
- Lesson: never swallow a cleanup error silently — log it; and an elevated creator plus a filtered-token worker is an access-denied trap.

### Note: PowerShell 5.1 .ps1 files must be ASCII-only (F0.4)
- Symptom: run_detached.ps1 v5 (stale-cleanup error message) failed to parse on the laptop: "Missing closing '}'", "Unexpected token ')'" at the throw line, and the wrapper here-string misparsed as code - while PSParser.Tokenize reported SYNTAX OK (it only lexes; brace matching is a parse check).
- Cause: the throw string contained an em-dash (U+2014). The file is BOM-free UTF-8; PowerShell 5.1 reads BOM-less files as the system ANSI code page (CP1252), where the em-dash's bytes E2 80 94 decode as `a"-` and the `"` (U+201D) terminates the double-quoted string early, corrupting the rest of the parse. Em-dashes in comments were harmless (v4 had them and worked); the one inside a double-quoted string broke it.
- Fix: replaced all em-dashes with hyphens (grep -P '[^\x00-\x7F]' now 0); re-transferred; the smoke job started cleanly.
- Lesson: keep .ps1 files ASCII-only. (Python files are fine with UTF-8 - Python 3 reads source as UTF-8 by default.)

### Note: Killing a detached job must match the whole process tree (F0.4)
- Symptom: after killing the dl-torch2 download job by its job name, the replacement job's file shrank (701 MB → 660 MB); two curl processes were found writing the same wheel file concurrently.
- Cause: the kill matched the command-line pattern 'dl-torch2', but the job script is `dl-torch.ps1` (shared across job names) — the job powershell survived, kept its loop running, and started a new curl alongside the replacement job's curl. The wheel file was corrupted by concurrent writers (and a truncation) and had to be deleted.
- Fix: kill by the broad pattern 'dl-torch' (wrapper + cmd + job powershell) plus any curl.exe, verify zero remain, and only then restart. A future improvement is a stop script that kills the wrapper's process tree (or a job object). Evidence: kill-dl-all.ps1 found and killed 2 curls + 2 powershells + 1 cmd; REMAINING DL PROCESSES: 0.
- Lesson: a detached job is a process TREE (wrapper → cmd → job → children); killing the wrapper alone orphans the rest.

### Note: Model downloads use HF_HOME=B:\p8\hf-cache and the hf-mirror (script RK3)
- Symptom: the laptop cannot reach HuggingFace directly.
- Cause: network restriction (script RK3).
- Fix: `HF_HOME=B:\p8\hf-cache` + `HF_ENDPOINT=https://hf-mirror.com` for that command only.
- Lesson: n/a (script rule).

## F1 - Evaluation sets and training data (2026-11-15)

### Decision: Retrieval is scoped to each question's own paper (F1.2)
- Context: script 3.5 step 3 says "retrieve top 10 per question by cosine similarity" without stating the candidate pool. QASPER questions are paper-specific and every gold evidence paragraph lives in the question's paper; context assembly (3.5 step 5) assumes a per-paper ranked list ("fill with the next-ranked non-gold chunks").
- Chosen: each question is ranked only against its own paper's chunks (docmind_ft/build_data.py main: rows_by_paper; retrieval.retrieve over one paper's pool). Evidence: F1.2 dry run 2026-11-15 — 46,411 chunks over 5.75M words; Q-DEV/Q-TEST splits valid.
- Rejected: corpus-wide retrieval across all 1,585 papers (gold chunks could be crowded out of the top 10 by other papers' chunks, breaking the gold mapping and the abstention design; the retrieved context would mostly be same-topic noise from other papers).
- Tradeoff accepted: the retrieval task is easier than corpus-wide (within-paper ranking); the gold_in_top10 rate measures within-paper retrieval quality, not corpus retrieval. The fine-tuned generator is still evaluated on identical frozen contexts as the baselines, so the comparison stays fair.
- Would revisit if: never after the F2.7 freeze (contexts are frozen in F1.6).

### Note: Chunk count 46,411, not the script's ~100,000 (F1.2)
- The script (F1.2) estimated "about 100,000 chunks". The dry run counted 46,411 over 5.75M words: at a 125-word step that is the correct arithmetic, not a data problem. The embedding run is correspondingly shorter than the 10-25 minute estimate.

### Note: Teacher prompt builder corrected to p7-v3 (F1.3)
- OpenCode's teacher.py called the vendored `query.build_prompt` (the M3 prompt: plain `[cN] (page P)` blocks, no canary). Script 3.4 requires p7-v3: `guardrails.build_prompt_v3` with `<<<cN page=P>>>` blocks, the rules/completeness blocks, and `Internal reference: <canary>`. Fixed before the pilot ran: `build_teacher_prompt` now takes a per-example canary (random `P8-<12 hex>` from the pilot) and calls `build_prompt_v3`; the V1 canary check is meaningful only with the canary actually in the prompt.
- Script 3.4 also asks how p7-v3 differs from p7-v2: it does not — `build_prompt_v2 = build_prompt_v3` in the vendored code (compatibility alias; the builder has rendered p7-v3 since P7.2).

### Decision: Distilled targets for training data (F1.3)

- Context: 150-example teacher pilot (qwen3:8b, p7-v3 prompt, V1–V4
  filter). Pass rate 79/150 (52.7%); fails V1=4, V2=5, V3=62, V4=0.
  Audit of 25 sampled accepted answers against the five-point rubric:
  23/25 acceptable (reports/F1-pilot-audit.md).
- Chosen: distilled targets for F1.4. Both pre-registered gates met:
  pass rate 52.7% >= 45%, audit 23/25 >= 23/25.
- Rejected: Option A (human-answer targets + best-gold citation). Not
  needed: the teacher's accepted answers are predominantly
  chunk-supported.
- Tradeoff: the audit passes exactly at the threshold. Both failures are
  hint-dependence — the teacher reproducing a reference detail absent
  from the cited chunks (dataset names; "binary cross entropy loss").
  V3 is the binding filter (62/71 fails). ~6/25 accepted answers carry
  a filler meta-sentence; harmless noise, kept as-is.
- Would-revisit: if F1.4's full-build acceptance audit shows the
  hint-dependence rate materially above the pilot's 2/25, tighten the
  filter (e.g. require cited-chunk token overlap) and re-run.

### Note: p0 probe runs without the hint (F1.4)

- Context: script section 3.5 step 5 says the p0-branch target is
  abstention "only if the teacher also fails to answer correctly from
  that context". Step 6 gives the teacher the hint block (human answer)
  for generation.
- Chosen: the p0 probe calls the teacher WITHOUT the hint. With the hint
  the teacher would parrot the human answer and pass V3 trivially, so
  every p0 example would be dropped as ambiguous and the abstention
  share could never reach 20%. The probe tests whether the gold-free
  context itself supports an answer.
- Tradeoff: the probe measures the teacher's unaided behaviour on
  gold-free context, which is the quantity the p0 formula needs.

### Decision: p0 = 0.00264 for the teacher build (F1.4)

- Context: script section 3.5 step 5 chooses p0 so the final abstention
  share is 20% +/- 3%. The calibration probe (200 A questions, no hint,
  seed 20261207, pilot ids excluded) measured r = 0.915 (183/200 fails).
- Chosen: p0 = 0.00264 from the pre-registered formula with A = 2101,
  U = 271, q = 0.527 (pilot pass rate), r = 0.915. Recorded in
  B:\p8\data\work\p0.json (job f1-calib-p0c, 2026-11-20).
- Consequence: only ~5-6 A questions fall in the p0 branch. Abstention
  comes almost entirely from the 271 unanswerable questions (10.5% of
  train, double the dev/test rate), so the script's expected p0 of
  0.10-0.12 does not apply to this data. Expected train.jsonl ~1,400
  with abstention share ~20%.

### Decision: I2 length exception for verbatim human targets (F1.4)

- Context: build_train.py's I2 gate (valid share >= 0.99) failed on
  train_nodistill.jsonl at 0.9834 (24/1,444 invalid). All 24 failures
  were word/sentence-rule violations on verbatim human answers (up to
  223 words, up to 5 sentences) - the length is the data, not a defect.
  The distilled file passed at 0.9903 and data25 at 0.9945.
- Chosen (Hamza, 2026-11-20): validate_trl_row / i2_stats take
  check_length=False for the nodistill file only; the word/sentence
  rules are skipped there, while structure, citation, canary and
  exact-abstention checks still apply. The 0.99 gate itself is
  unchanged. After the fix: train 0.9903, nodistill 1.0, data25 0.9945.
- Note: the teacher filter V1 does not check sentence count, so 14
  distilled targets have 4-6 sentences. They sit inside the 1%
  tolerance (train passes at 0.9903); no action.
- Result: train.jsonl 1,444 rows (1,171 distilled + 273 abstentions),
  gold pass rate 55.8%, abstention share 18.9% (target 20% +/- 3%).
  Below the 1,500-row target - recorded deviation, not a gate failure.

### Note: HOLD fetch verified 24/24; extracted-text quirks for authoring (F1.5a)

- Context: fetch_heldout.py downloaded the 24 P7-manifest papers to B:\p8\data\holdout\; all SHA-256 verified, 0 BLOCKED; extracted page counts match the manifest for all 24 (total 1,259,370 chars). Sol independently re-verified one PDF hash against the manifest and ran the full suite herself (124 tests, ruff + format clean).
- Chosen: authoring (F1.5b) works from the extracted .pages.json files. Two text quirks to respect when writing verbatims: (1) line-break hyphenation is preserved in the extracted text ("comprehen-\nsive"), so a verbatim must never span a hyphenated break; (2) undecodable glyphs appear as the replacement character (U+FFFD), never include them in a verbatim. The verifier catches both, but authoring around them saves fix cycles.
- Note: fetch_heldout.py stops at the first BLOCKED paper (returns 1) instead of continuing with the rest; a re-run resumes from the cache, so the cost is one extra run. Not worth changing while 0 papers are blocked.
- Note: the verifier's retrieval path was unit-tested with a mocked embedder, so Sol ran a synthetic 2-item end-to-end check with the real MiniLM embedder before authoring: 2/2 passed, the answerable item retrievable. The mocked-retrieval risk is retired.

### Note: HOLD questions authored and verified (F1.5b)

- Context: 96 questions authored (84 answerable, 12 unanswerable; factual 24, numeric 24, explanation 24, detail 12), one paper at a time from the extracted texts, verifier-gated per batch of 6 papers. Papers 1-12 in manifest order carry the unanswerable item each.
- Verification (Sol): re-ran scripts/verify_holdout.py herself - 96/96 passed, 0 failed, retrievable 66. Read 36 items in full (all 12 unanswerables, all 24 friction-paper items, a seeded 12-item sample): questions self-contained, gold answers sound, accept patterns cover real paraphrases (en-dash/hyphen, Greek-letter spellings, number formats). The PICO expansion question (h13) was checked against the paper text: the paper itself uses "Comparator", so the gold answer is correct.
- Retrievable: 66 of 84 answerable questions have a key fact in the retrieved top-10; the 18 unretrievable are KEPT per section 3.6 (the set must not tilt toward easy retrieval). The groundable ceiling (section 3.8) will reflect this at evaluation time.
- Known nits for the F1.5c fix round: h92 ("Which framework optimizes the hyperparameters?") and h88 ("Which dataset is used for comprehensive evaluation?") have no topic hint; add one to each question.

### Note: HOLD second pass complete; HOLD frozen (F1.5c)

- Second pass (local qwen3:8b, evidence text only, 84 answerable items): 14 flagged; 13 fixed by adding accept patterns (model answered correctly, phrasing unmatched); 1 kept as "model error, kept" (h70: model answered Kendall tau = 0.667; the paper states Spearman rho = 0.853 for the asked metric, gold correct — verified against the paper text); 0 removed.
- Topic-hint edits (not flagged): h88 ("...of the proposed framework"), h92 ("...of the SSI-GAN model").
- One detail caught in the v1-vs-v2 diff (not in the session report): h65's old pattern (scale of 1 to 4) was removed when the replacement (1 to 4) was added — correct, the old one was broken by bold markup in the model answer.
- Final verifier: 96/96 passed, retrievable 68/84 (up from 66 after the two question edits); 16 answerable items remain unretrievable and are kept per §3.6.
- Freeze: SHA-256 of holdout_questions.jsonl recorded in evaluation/gates.json meta.holdout_sha256 (43b7637e2841b81eef50e8745b7275f2abeadaec5af975c3423e631a5be6a8b3). The F1.5c root gates.json was a duplicate in the wrong location (Sol's prompt said "repo root") and was deleted; evaluation/gates.json is the canonical gate file. meta.frozen_at stays null until the F2.7 full freeze.
- Spotcheck sheet: reports/holdout-spotcheck.md (10 items, seed 20261207) for [H5].

### Note: Frozen contexts built and verified reproducible (F1.6)

- PAPER16 vendored: evaluation/paper16/questions.py copied from P7 (exactly the 16 ids d01-d12 + a01-a04; the 4 web questions excluded); field-by-field comparison against the P7 original: 0 diffs. Transformer paper attention.pdf hash-verified against the P7 corpus manifest (bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697); extracted to B:\p8\data\paper16\attention.pages.json (15 pages, 39,600 chars).
- Contexts (evaluation/contexts/): contexts_qdev 200 rows (sha256 1e6a9acecb34900e46d62db27a5e10bb9bc9daf1eb45a14a44b0e7ffe9718ead), contexts_qtest 400 (867228f1d345327cb0d77cfdaafc955b0f9a24bd748895f144d1ea3b61948bac), contexts_hold 96 (4e51514b0b1dabace57b04a3b114eaf6b9abeca95b616f777624bd12377ce044), contexts_paper16 16 (d5ac1fe4a34af4f2478bdcea690d686a7607e7846d77f6c5e10574312be505d1). Plain top-10 cosine within the question's own paper, no gold insertion; chunk texts not stored (re-derived from paper text).
- Short papers: 1 Q-DEV row has 5 chunks and 10 Q-TEST rows have 5/8/9 chunks (papers with fewer than 10 chunks) — expected, not a defect.
- Reproducibility: the build was run twice by OpenCode and once more by Sol — all three runs byte-for-byte identical (same four hashes). Hashes recorded in reports/hashes.json (git-ignored) and here.
- pyproject.toml: evaluation/paper16/questions.py added to ruff's exclude list so the vendored file is never reformatted (same treatment as docmind_ft/vendor).

### Note: Leakage gate I1 passed; F1 complete (F1.7)

- Gate I1 PASSED (scripts/check_leakage.py, exit 0): paper-id overlap zero (train 888 / dev 144 / test 271 papers); title overlap zero (1,585 QASPER titles vs 24 HOLD titles + Transformer title); 13-gram matches zero (train 5,204,916 instances / 1,586,838 distinct vs 195 eval distinct). Report: reports/F1-leakage.md.
- Seeded-leak tests (tests/test_leakage.py) detect all three planted leak types (shared paper id, shared title, shared 13-gram).
- DATA.md finalized (train files, HOLD, PAPER16 + contexts with hashes, I1 result).
- CI fix by Sol (verification): the leakage smoke test and the PAPER16 contexts test read laptop data files with no skip guard and would have failed on the CI runner. Guards added in the F1.4-established style (skip when the artifacts are absent); verified to trigger on missing data and to pass with data present. Full suite: 145 tests pass, ruff clean.
- F1 verdict: PASS (reports/F1-verdict.md). [H5] requested.

### Note: F2.1 generation harness and metrics implemented (F2.1)

- Files: `docmind_ft/generate.py`, `docmind_ft/metrics.py`,
  `scripts/run_eval.py`, `scripts/compute_metrics.py`,
  `tests/test_generate.py`, `tests/test_metrics.py`.
- Harness: `dev` reads `contexts_qdev.jsonl`, `qtest`/`hold`/`paper16`
  read their frozen files; p7-v3 prompt via the vendored
  `build_prompt_v3`; canary `P8-<12 hex>` from `random.Random(20261207)`
  consumed once per context row, so a resumed run keeps the stream
  aligned; greedy decoding, `max_new_tokens=200`, batch 1 for `hf` and
  `ollama`. Rows are append-only and store canary, seed, model/base id,
  revision, adapter SHA-256, token counts and seconds; the prompt is not
  stored (it is re-derivable, and HOLD/PAPER16 paper text must not be
  redistributed).
  The provider backend keeps the vendored P7 adapter's completion limit
  (1024) and records it as the effective `max_new_tokens`; R is scored
  from one sample, as section 3.10 states.
- I7: a test split needs `DOCMIND_FT_ALLOW_TEST=1`, a model in
  {B0, B1, FT-main, FT-nodistill, FT-r64, FT-data25, R}, and no earlier
  ledger line for the same (model, split). R is allowed only on HOLD and
  PAPER16; PAPER16 allows only R; the service-path split
  `PAPER16-service` belongs to F6 and is not a harness split. The ledger
  line is appended only after a run completes, so resuming an interrupted
  run is allowed; a second completed run is refused.
- Metrics: SQuAD normalization reuses the vendored `clean`; yes/no uses
  the output's first word; only `[cN]` markers are removed before text
  scoring (other brackets stay); `[c1, c2]` is unrecognized; HOLD accept
  patterns run on lowercase/collapsed whitespace with the strict
  verbatim share beside them; PAPER16 reuses the vendored
  `score_key_facts`; groundability and bleed use the concatenated
  retrieved context; bootstrap resamples papers (10,000, seed 20261207).
- Scoring join: the prompt numbers chunks `c1..cN` in context order, so
  `scripts/compute_metrics.py` maps gold raw chunk ids to those short ids
  before `citation_support`/`gold_recall`; an output id outside the split
  fails instead of silently scoring zero rows.
- Verification: 226 tests pass; `ruff check` and `ruff format --check`
  clean; a fake-backend smoke run on 5 frozen Q-DEV rows produced the
  full metric set. No model was run and no test split was generated;
  [H3] still blocks F2.2.

### Note: F2.1 verified by Sol; harness + metrics PASS (F2.1)

- Full reads: `docmind_ft/generate.py`, `docmind_ft/metrics.py`,
  `scripts/run_eval.py`, `scripts/compute_metrics.py`,
  `tests/test_metrics.py` (60), `tests/test_generate.py` (21).
  I7 guard, seeded canary stream (aligned on resume), append-only
  resume, 14-field rows with no prompt field, three backends
  (hf greedy/200 tokens/batch 1, ollama temp 0, provider vendored
  limit 1024), section 3.8 metrics incl. paper-cluster bootstrap
  (10,000 resamples) - all sound.
- Sol's own runs: pytest 226 passed, ruff check + format clean
  (52 files). CI simulation in a venv with only requirements-ci.txt
  (B:\p8\ci-venv): 225 passed + 1 skipped (fastembed alignment
  test, by design) - the unpushed batch is CI-safe. End-to-end
  smoke (fake backend, 5 real Q-DEV rows, real resolver + metrics
  join) produced the full metric set.
- Chunk resolution: all 7,087 frozen-context references resolve to
  text through the real resolver (0 failed); question loaders return
  5049/5049/96/16. The session report's "6,956 chunks" is wrong;
  7,087 is the reference count (5,638 distinct ids).
- Corrected the session note above: 223 tests -> 226 tests.
- Nit (pinned by test, negligible): `format_valid` counts `[cN]`
  markers as words toward the 120-word limit, while
  `mean_answer_length` strips them. Real answers are ~40 words.
- No ledger file exists; no test split was generated. Peak-VRAM
  capture and I4 determinism still wait on [H3] (base model).

### Note: B0 baseline on Q-DEV complete (F2.2)

- B0 (Llama 3.2 3B Instruct, 4-bit NF4, P7 prompt as-is) on Q-DEV (200
  questions): answer_f1 0.185 (extractive 0.199, free_form 0.124, yes_no
  0.192), format_valid 0.32, citation_valid_share 0.735,
  answers_with_valid_citation 0.573, citation_support 0.302, abstain_acc
  0.25 (3/12 unanswerable), over_refusal 0.111, gold_recall 0.814,
  mean_answer_length 91.85 words, generated_tokens_mean 135.9,
  seconds_p50 16.48, tokens_per_second 7.57. Outputs:
  evaluation/results/b0_dev.jsonl (sha256
  400d3dd95470f95987df1e31a5acd1019f639018544e2f0d5261cc897bd43fbe) and
  evaluation/results/metrics_b0_dev.json.
- Deviation from the script: outputs live under evaluation/results/
  (the harness convention) instead of evaluation/baselines/b0_dev.json.
  run_eval.py writes JSONL and compute_metrics.py reads from
  evaluation/results/; the script's path is superseded.
- Run history: job f2-b0-dev wrote 58 rows, stopped 04:30 on Hamza's
  instruction; resumed as f2-b0-dev2, wrote the remaining 142, .done
  06:29 (questions 200, written 142, skipped 58). The harness resume is
  verified working (skip is O(1), no regeneration of finished ids).
- Power: the run was ~1 row/min under the Balanced scheme (GPU capped
  at ~15 W); switching to High performance via powercfg /setactive
  (worked non-elevated over SSH) raised draw to ~47 W and the rate to
  ~10 rows/min. Sleep-Never set on AC for overnight runs. Peak VRAM
  observed 7,937 MiB of 8,188.
- The resumed load took ~20 min vs ~10 min for the first load (busier
  laptop: Chrome, VS Code); observation only, not a defect. A 25-min
  "no new rows" scare during the resume was the slow load, confirmed
  by py-spy (process was mid-generation, healthy).
- I4 determinism and the formal peak-VRAM capture are still pending
  (deferred to after the F2.6 B0 sealed runs).

### Note: Provider limits probed (F2.4)

- One tiny Groq call through the vendored adapter (openai/gpt-oss-120b,
  reasoning low): the key loads from .env and the call succeeded.
  Rate-limit headers: 1,000 requests/day (999 remaining), 8,000
  tokens/min (7,906 remaining). Our P8 budget (60/UTC day) binds, not
  Groq's limits. Recorded in evaluation/results/provider-limits.json.
- The probe reply was empty: max_completion_tokens=16 was consumed by
  reasoning tokens. Real F2.5 calls use the vendored 1024 cap, so this
  is a probe artifact, not a provider problem.
- Pacing: vendored buckets hosted_rpm=20, hosted_tpm=8000 (90%
  effective). F2.5's ~2,300-token prompts estimate ~3,600 tokens each,
  so ~2 calls/min steady-state; 112 reference calls take about an hour
  of wall time, split 60 + 52 across two UTC days.
- Provider budget used: 1/150 (this probe).

### Note: F2.5/F2.6 sealed runs in progress (partial, 2026-11-23)

- F2.6 B0 Q-TEST complete: 400/400 rows, sha256
  9849ca13538a8e868491223ee83d869447970acb642b14406a07f4357b628786,
  ledger line written. No metrics computed (sealed until F5).
- F2.5 R PAPER16 complete: 16/16 rows, sha256
  30057754395d18ce123720f9031f7e18ca1459a626157e8e71dcad0f999a10c3,
  ledger line written.
- F2.5 R HOLD partial: 59/96 rows (batch 1: 38, batch 2: 21). Batch 2
  failed 08:13 on Groq's 200,000 tokens/day limit (Used 199,240) — a
  limit the F2.4 probe headers do not show. The vendored adapter raised
  "provider daily limit reached" cleanly, no blind retry. Resume when
  tokens free up (rolling 24h window); one retry only on UTC 2026-11-23
  (per-day budget: 22 used, 37 rows remain, 1 spare).
- Provider budget used: 77/150 total (probe 1, PAPER16 16, HOLD 59,
  one 429). UTC 2026-11-22: 55/60. UTC 2026-11-23: 22/60 so far.
- Two wrapper fixes this session: (1) `cd /d` is cmd syntax and fails
  in PowerShell — the first F2.6 Q-TEST and F2.5 PAPER16 launches died
  at startup; plain `cd "path"` works (recorded in AGENTS.md).
  (2) The vendored adapter's llm_max_wait_seconds default (20s) is too
  small for a sustained sweep against the 7,200/min token bucket —
  PAPER16 died on the 4th call; set DOCMIND_LLM_MAX_WAIT_SECONDS=180
  in the provider wrappers (config only, vendored code untouched).

### Note: I7 guard corrected — B0/B1 run on PAPER16 (F2.6)

- The F2.1 harness refused non-R models on PAPER16. That restriction
  has no basis in the script: section 3.10 declares B0 and B1 without
  a split restriction (only R is restricted, to HOLD and PAPER16), F2.6
  runs B0 and B1 on Q-TEST, HOLD and PAPER16, and the F2.8 freeze check
  expects ledger lines for B0 and B1 on all three sets. The guard
  block was removed (4 lines) and the test now asserts B0-on-PAPER16
  is allowed; the R-on-Q-TEST refusal is unchanged and correct.
- Verified: full suite 226 passed, ruff check + format clean.

### Note: F2.6 B0 sealed runs complete (2026-11-23)

- B0 Q-TEST 400/400 (sha256 9849ca13), B0 HOLD 96/96 (sha256
  1469c336), B0 PAPER16 16/16 (sha256 128a5d2c). All three ledger
  lines written. No metrics computed on any test split (sealed).
- B1's three sealed runs wait for F2.3 (prompt-override harness
  change, OpenCode step, needs Hamza awake). R HOLD is 63/96,
  blocked on Groq's 200k tokens/day limit until ~07:30 CST Nov 24.

### Note: I4 determinism passes; peak VRAM captured (F2)

- I4: the first 100 Q-DEV questions run twice with B0 (greedy, one
  loaded model). Identical outputs 100/100 (share 1.0). The two
  metrics files differ only in the output path and wall-clock timing
  (seconds_p50 15.09 vs 15.08); every content metric is identical.
  I4 PASSES.
- Formal peak VRAM during the I4 runs: 7,925 MiB of 8,188 (10s
  nvidia-smi polling). Consistent with the 7,937 MiB observed
  informally during F2.2.

### Note: F2.3 prompt-override harness verified; B1 v1 drafted (F2.3)

- Harness change (OpenCode, verified by Sol): docmind_ft/prompts.py
  renders variant templates ({canary}, {context_blocks}, {question})
  with the vendored sanitize_context; run_generation() takes an
  optional prompt_file (missing file raises before any output is
  written); run_eval.py gains --prompt-file (missing file exits 2).
  Default path proven byte-identical to build_prompt_v3 by test.
- B1 v1 (evaluation/baselines/b1_v1.txt): p7-v3 rules + completeness
  plus stricter format instructions only (1-3 sentences, <=90 words,
  cite every claim, <=25-word quotes, answer text only). No
  abstention sentence yet (iteration 2), no exemplar (iteration 3).
- Nit, not blocking: the variant blocks add <<<end cN>>> closers
  that the vendored builder does not emit, so they are not
  p7-v3-identical as first reported. Harmless delimiters; B1 is a
  different prompt by design, and no metric reads prompt closers.
- Verified: 233 passed, ruff check + format clean (54 files).

### Note: B1 iteration 1 on Q-DEV (F2.3)

- B1 v1 (stricter format instructions only): answer_f1 0.2694 (B0:
  0.1847), format_valid 0.84 (B0: 0.32), citation_valid_share 0.878,
  citation_support 0.4505, mean answer length 33.7 words (B0: 91.9).
  Outputs sha256 2e7cd2ed, 200/200 rows.
- Weak spot: abstain_acc 0.083 (1/12; B0: 0.25) with over_refusal
  0.026 — the model now answers nearly everything. Iteration 2 adds
  the exact abstention sentence + when to use it (script F2.3, second
  allowed edit). Iterations recorded in
  evaluation/baselines/b1_iterations.json.

### Note: B1 iteration 2 on Q-DEV (F2.3)

- B1 v2 (v1 + exact abstention sentence): answer_f1 0.2658 (v1:
  0.2694), format_valid 0.82 (v1: 0.84), citation_support 0.4586,
  abstain_acc 0.167 (2/12; v1: 1/12). Outputs sha256 14d2659d.
- Selection so far: v1 and v2 tie on answer_f1 (diff 0.0036, within
  the 0.01 band), so format_valid decides — v1 leads. Iteration 3
  (last allowed) adds one compact invented exemplar (Marisol coral
  survey, fictional) demonstrating a cited answer.

### Note: B1 iteration 3 + frozen B1 prompt (F2.3 complete)

- B1 v3 (v2 + one invented exemplar, last allowed edit): answer_f1
  0.2712, format_valid 0.895, citation_valid_share 0.936,
  citation_support 0.411, abstain_acc 0.167 (2/12), mean answer
  length 31.9 words. Outputs sha256 fc4c520b, 200/200 rows.
- Selection (script rule: highest Q-DEV answer_f1, tie within 0.01
  -> higher format_valid): all three iterations tie on answer_f1
  (v3 0.2712, v1 0.2694, v2 0.2658); v3 wins the tie-break on
  format_valid (0.895) and is also highest outright. v3 is the
  frozen B1 prompt, copied byte-identical to
  evaluation/baselines/b1_frozen.txt (sha256 f8ca1d4a).
- Note: citation_support dipped in v3 (0.41 vs v2 0.46) while
  citation validity rose — the exemplar made citations more
  frequent and well-formed but slightly less often supporting.
  Abstention stays weak (2/12) across all iterations; prompting
  alone does not fix it — this is the fine-tuning target.
- First v3 launch (f2-b1-dev-v3, 02:10) failed in 60 s: Bodycam
  held 5.6 GB of GPU, model load OOM'd, 0 rows. Relaunched as
  f2-b1-dev-v3b after the game closed and tunnel wedge #3 cleared
  (03:13-04:21, ~68 min, proxy layer, laptop IP unchanged).

### Note: B1 sealed runs complete (F2.6)

- B1 (frozen v3 prompt) on all three sealed sets, job
  f2-b1-sealed-b: Q-TEST 400/400 (sha256 67175512), HOLD 96/96
  (ac8b56a3), PAPER16 16/16 (93a8c718). All three ledgered in
  reports/test-eval-ledger.jsonl (7 lines total). NO metrics
  computed — sealed until F5.
- First launch (f2-b1-sealed) failed in 60 s, exit 2: the wrapper
  used `--split test` (invalid; the split is `qtest`) and was
  missing `DOCMIND_FT_ALLOW_TEST=1` (I7 guard). Fixed wrapper
  re-ran clean. Lesson: copy the B0 sealed wrapper form exactly
  for test-split runs.
- Remaining for F2.6: R HOLD 63/96 (resume cron fired 07:30 today).

### Note: R HOLD complete (F2.5)

- R on HOLD: 96/96 rows (resume wrote 33, skipped 63), sha256
  ed586e61, ledger line written (8 lines total). Provider budget
  now 115/150.
- The 07:30 resume (f2-r-hold4) failed in 60 s on Groq 403: the
  old key was revoked account-level, not the token limit. Hamza
  rotated the key in .env (verified 200 on the models endpoint);
  re-run as f2-r-hold5 finished 15:23 CST. The same key is also
  his OpenCode provider key — rotate there too if not done.
- F2.6 sealed generation is now fully complete (B0 + B1 on
  Q-TEST/HOLD/PAPER16, R on HOLD/PAPER16). F2.7 gate freeze waits
  only on [H5].

### Note: Ponytail audit fixes (2026-11-24, after F2 PASS)

- /ponytail-audit returned 20 findings (5 Must, 10 Should, 5 Nice).
  Sol judged all five Must items real; none invalidated any F2 result
  (B0/B1/R runs used pinned revisions, correct output files, full row
  counts, and the frozen prompt). Batches A (Must 1-5), B (Should 6-9),
  and C (12-18, 20 + README) were implemented by OpenCode and verified
  by Sol: ruff clean, 262 tests pass, verify.ps1 -Milestone F2 PASSED,
  I7 recomputation 8/8 lines 0 problems, secret scan 0 hits, plus live
  refusal checks (frozen rebuild, missing --revision, foreign resume
  rows, partial metrics).
- What changed: resume validates model/split/model_id/backend/revision/
  adapter before skipping and refuses duplicates and foreign ids;
  frozen inputs refuse rebuilds without --force and hashes.json is
  merged, not replaced; compute_metrics requires full coverage by
  default (exit 2) with --allow-partial marking output partial; empty
  training files score I2 0.0 and the build fails above 0.5 abstention
  share; test splits require --revision matching the frozen revision;
  test runs take an atomic O_EXCL claim under
  evaluation/results/.claims/; the detached runner takes args via JSON
  (no cmd.exe) with -TimeoutMinutes; truncated final JSONL lines
  recover on resume; HF loads use the .env token; rows record
  prompt_sha256; B1 requires the frozen prompt file on every run;
  evaluation/gates.lock commits the frozen hashes and CI runs
  --verify-freeze; verify.ps1 implements F2; README updated;
  requires-python is now >=3.10 with ruff target py310.
- Skipped items 10/11 (V3 yes/no lead-in, V4 near-copy
  case-sensitivity): the teacher build is done and train.jsonl is
  frozen, so fixing the filters changes nothing. Recorded as known
  limitations of the frozen training data, not fixed.
- Deferred item 19 (CI audits only the tiny CI requirements): hygiene
  for a research repo, not correctness.
- Stale claims: a hard-killed test run can leave a claim file in
  evaluation/results/.claims/. Remove it manually before retrying;
  the file carries pid + time so a stale one is identifiable.
- Known follow-up: the --revision guard currently applies to every
  backend on test splits, but provider/ollama runs have no HF
  revision. Scope it to the hf backend only (small fix, not blocking:
  no provider test runs are planned and R is split-restricted to HOLD
  and PAPER16 by the test guard).

## F3 - Training pipeline and smoke tests (2026-11-25)

### Decision: Pre-tokenized dataset + skip_prepare_dataset via dataset_kwargs
- Context: the trainer pre-tokenizes train.jsonl through build_example (labels masked by construction, -100 on prompt tokens). TRL 1.12's SFTTrainer would otherwise re-tokenize from prompt/completion columns, which no longer exist after filtering.
- Chosen: pass the pre-tokenized dataset (input_ids/labels/attention_mask) with SFTConfig(dataset_kwargs={"skip_prepare_dataset": True}). Verified from the installed TRL 1.12.0 source: skip_prepare_dataset is ONLY supported inside dataset_kwargs (trl/trainer/sft_config.py:58-60; trl/trainer/sft_trainer.py:1271-1273), and the trainer requires a labels column when skipping preparation (sft_trainer.py:1695-1706). Evidence: F3.1 verification, 2026-11-25.
- Rejected: top-level SFTConfig(skip_prepare_dataset=True) (not a field -- raises TypeError); passing a plain TrainingArguments to SFTTrainer (converts to SFTConfig with defaults, losing the skip flag -- the round-4 bug); falling back to transformers Trainer (unnecessary once the dataset_kwargs form was verified).
- Tradeoff accepted: the trainer depends on TRL's skip-prepare path; a TRL upgrade needs the dataset_kwargs form re-checked.
- Would revisit if: a TRL upgrade removes or renames the skip-prepare path.

### Decision: completion_only_loss NOT passed to the trainer
- Context: the config sets completion_only_loss: true, and TRL's SFTConfig has the field. But with skip_prepare_dataset the trainer uses labels as-is; the flag only matters during dataset preparation, which is skipped.
- Chosen: leave completion_only_loss as None (TRL auto-detects False for a dataset without prompt/completion columns) and rely on the pre-tokenized labels, which encode the mask by construction and are verified by the I3 gate (20/20). Evidence: trl/trainer/sft_trainer.py:1200-1203, 1592-1598.
- Rejected: passing completion_only_loss=True (redundant with skip_prepare_dataset; risks the trainer re-deriving a mask from columns that do not exist).
- Tradeoff accepted: the config's completion_only_loss: true describes the DATA (labels masked), not a trainer flag -- the comment in train.py records this.
- Would revisit if: the pre-tokenization path is ever replaced by TRL dataset preparation.

### Decision: Dev-loss set uses ALL 374 eligible dev questions (~220 kept expected)
- Context: the F3.1 target was ~300 dev-loss rows, but after excluding Q-DEV questions (200) and Q-DEV papers (144), only 374 dev questions remain eligible, and the teacher keep rate is ~60% (F1.4: 1,444 kept from 2,372; dry runs 6/10 and 2/5).
- Chosen: sample all 374 eligible questions; expected ~220 kept rows. The set is a training diagnostic (loss curve + overfitting signal), not a benchmark, so ~220 rows is sufficient. Evidence: build_dev_loss.py dry runs, 2026-11-25.
- Rejected: capping at 300 sampled (~180 kept -- fewer rows for no benefit); relaxing the Q-DEV paper exclusion (violates the F3.1 spec); using QASPER test questions (Q-TEST is sealed until F5).
- Tradeoff accepted: the dev-loss set is smaller than the ~300 target; the report records the exact kept count.
- Would revisit if: never -- the set is built once from the fixed eligible pool.

### Decision: Tokenizer hash from the local HF snapshot, computed before training
- Context: model_metadata.json needs the tokenizer's SHA-256. The round-2/3/4 code hashed files after save_pretrained, from paths that did not exist (a "tokenizer" subdir that save_pretrained never creates), crashing or falling back to a placeholder.
- Chosen: hash the tokenizer files (tokenizer.json, tokenizer_config.json, special_tokens_map.json, vocab/merges) from the local HF snapshot dir via snapshot_download(local_files_only=True), computed once before training so the per-checkpoint callback can use it. Raises FileNotFoundError when no tokenizer file is present -- never a placeholder hash.
- Rejected: hashing the save_pretrained output dir (the files land in the run root, mixed with checkpoints -- fragile to enumerate); hashing the tokenizer object (hash() is not stable across runs).
- Tradeoff accepted: the hash covers the snapshot files, not the in-memory tokenizer -- the two are identical by construction (the tokenizer is loaded from that snapshot).
- Would revisit if: never.

### Decision: I2-invalid dev-loss rows dropped at assembly
- Context: the first full dev-loss build (2026-11-25 03:40) kept 204 rows but the gate failed at I2 valid share 0.9853 < 0.99: 3 rows had teacher answers of 4-5 sentences (lines 10, 139, 157), breaking the 1-3 sentence rule.
- Chosen: filter assembled rows with validate_trl_row -- the same function i2_stats uses -- before writing data/dev_loss.jsonl, and record the dropped count in the stats report. The gate still re-verifies the written file independently. Result: 201/201 valid, I2 share 1.0, all six overlaps 0. Evidence: build_dev_loss.py re-runs, 2026-11-25.
- Rejected: regenerating the 3 answers (more work; the same teacher may repeat the verbosity); lowering the 0.99 threshold (weakens a pre-registered gate for 3 rows).
- Tradeoff accepted: 201 rows instead of 204; the set is a training diagnostic, so the difference is immaterial.
- Would revisit if: never -- the set is built once from the fixed eligible pool.

### Decision: --force rebuilds the assembled set only, never the teacher output
- Context: the original --force deleted both data/dev_loss.jsonl AND the teacher-out file (374 rows, ~25 min of local teacher calls), so any rebuild re-taught from scratch. The teacher phase is resumable by design (it skips question_ids already present), so deleting its output defeated the resume.
- Chosen: --force removes only the assembled data/dev_loss.jsonl; the teacher-out file is kept and reused (zero new teacher calls on rebuild). A full re-teach needs a manual delete of the teacher-out file. Evidence: the 2026-11-25 re-runs printed "nothing to do; all sampled rows are already present".
- Rejected: keeping the delete-both behavior (wastes ~25 min per rebuild); a separate --rebuild flag (unnecessary once --force is fixed).
- Tradeoff accepted: a genuinely stale teacher output must be deleted by hand.
- Would revisit if: never.

### Decision: Warmup ratio translated to warmup_steps (TRL 1.12 has no warmup_ratio)
- Context: TRL 1.12's SFTConfig has warmup_steps but no warmup_ratio field, so passing the config's warmup_ratio through fails. The full run needs ~3% warmup over 180 total optimizer steps.
- Chosen: compute warmup_steps = int(ratio x total optimizer steps) via the warmup_steps_for helper in docmind_ft/train.py; 180 total steps -> 5 warmup steps. The helper caps the total at max_steps when set (smoke run: max_steps=5 -> 0 warmup steps). Covered by tests in tests/test_train.py. Evidence: 5-step smoke run 2026-11-25 (checkpoint-5 saved, eval_loss 0.7897).
- Rejected: dropping warmup (loses the warmup the training plan specifies); post-hoc attribute assignment (setting warmup_ratio on the built config object would be silently ignored by SFTConfig).
- Tradeoff accepted: the ratio is quantized to whole steps (5 steps for 3% of 180, i.e. 2.8% actual).
- Would revisit if: a TRL upgrade reintroduces warmup_ratio (then drop the helper and pass the ratio directly).
### Decision: F3 close-out (corrected)

- **F4 sizing (corrected)**: measured micro-step pace m approx 8-10 s at GA 1 (probes). F4 budget: 30 h GPU cap, 6 h main-run cap. At GA 16: 180 x 16 x 8 / 3600 = 6.4 h blended (m approx 8 s); 180 x 16 x 10 / 3600 = 8.0 h blended (m approx 10 s). At GA 1: 180 x 8 / 3600 approx 0.4 h; 180 x 10 / 3600 approx 0.5 h. No GA reduction required. Required train_main.yaml changes before F4 (config only, gates untouched): logging_steps 1, eval_on_start true (now passed through by step 1c), save_steps 2. Flaky-save fix: copy model config from local HF snapshot to output dir before PEFT save (network-independent, prevents remote config fetch timeout). Provider budget: 115/150 used; no further spend before F5.

- **Long probe outcome**: the 06:12 re-run of the long variant died with a clean torch.OutOfMemoryError at step 0 backward (attempted 812 MiB, 46 MiB free, 6.10 GiB allocated) after the Sysmem Fallback policy was set to Prefer No Sysmem Fallback. No BSOD. Long sequences exceed 8 GB; F4 needs a max_length filter (Hamza decides the cutoff).

- **F3.3 learning test (verified)**: 64 micro-steps (8 epochs) at GA 1, lr_scheduler_type constant_with_warmup, warmup_ratio 0.125 (warmup 2 steps out of 16 total), LR 2e-4, max_steps 64, logging_steps 1, --no-final-eval, data/learn8.jsonl (8 examples, 2 abstention + 6 answerable). Trained to convergence (loss 0.0001 at step 64). Criterion (i): mean loss of last 8 steps = 0.000582 <= 0.30 x mean of first 4 steps = 1.820. Criterion (ii): in a fresh process, after reloading the adapter and calling model.eval(), greedy outputs equal the targets (whitespace-normalized, exact) for all 8/8 targets (verified by Sol running scripts/eval_learn8.py). Criterion (iii): no NaN. Adapter size 48.7 MB. Recorded as Class B deviation in DECISIONS.md.

- **F3.4 resume test (not yet exercised)**: a 12-step run completed (cosine LR, 1.5 epochs, train_runtime 94.85s, train_loss (mean) 1.357, peak VRAM 5.98 GB, checkpoints at steps 4/8/12). This run completed before heartbeat step 6, so the external kill-resume protocol (HO-2) was not triggered. The resume test is still outstanding — Hamza must perform the external kill by hand at heartbeat step 6, then resume with --resume-from runs/ft-resume/checkpoint-4 --max-steps 12. Note: this run wrote to runs/ft-main (wrong output dir) and clobbered the F0 smoke artifacts (checkpoint-5 deleted; the smoke's adapter, train_loss.csv and trainer_state.json overwritten). The smoke's results are preserved in the written record; the next resume run must use --output-dir runs/ft-resume. Both F3.3 and F3.4 recorded as Class B deviations in DECISIONS.md until fully verified.

- **d2 deviation**: not used. GA remains at 1; LR 2e-4 cosine schedule verified at GA 1 only.


### Decision: F3.4 resume verified PASS + torch 2.6.0 upgrade (2026-11-26)

- Context: the first 12-step F3.4 run completed in 105 s (07:23:13-07:24:58) before Hamza's HO-2 kill landed (PID 22336 already gone when he ran Stop-Process at ~07:28), so the external kill never happened. The resume was then attempted from the valid checkpoint-4 and failed in 30 s: transformers 5.16.1's check_torch_load_is_safe() is a hard version gate (no escape hatch) requiring torch >= 2.6 for torch.load (CVE-2025-32434), and the env had torch 2.5.1+cu121. So resume-from-checkpoint was blocked on the torch version.
- Chosen: upgrade torch 2.5.1+cu121 -> 2.6.0+cu124 (Hamza approved 2026-11-26 ~07:34, on the basis that it unblocks resume, which is a reliability/quality gain for F3.4 and F4 crash recovery, not a model-quality gain). The upgrade also required torchvision 0.20.1+cu121 -> 0.21.0+cu124 and torchaudio 2.5.1+cu121 -> 2.6.0+cu124: the old torchvision broke the peft/transformers import (RuntimeError: operator torchvision::nms does not exist) because its compiled ops were built for torch 2.5.1. After the upgrade, torch 2.6.0+cu124, cuda 12.4, cuda_available True, the transformers gate passes, and the full stack imports (transformers 5.16.1, trl 1.12.0, peft 0.20.0, bnb 0.50.2, accelerate 1.14.0, datasets 5.0.1).
- F3.4 resume (job p8-f3-resume3, 08:02-08:03, exit 0): VERIFIED PASS. (i) Resumed log starts at step 5 (train_loss.csv steps 5-12). (ii) Final global_step 12. (iii) LR at step 5 after resume = 0.00015 = pre-kill (exact match; the full LR trajectory matches). Step-5 loss identical (1.100192666053772); steps 6-12 differ <1% (torch 2.6.0 kernel drift). Note: the resumed adapter is saved in F32 (97.3 MB) vs BF16 (48.7 MB) -- a resume-path dtype quirk, same 392 tensors, not a correctness issue. The top-level trainer_state.json is not written by a resumed run (the authoritative record is in checkpoint-12/trainer_state.json); the failed resume attempt (p8-f3-resume2) also overwrote runs/ft-resume/train_loss.csv with a header-only file and removed the first run's top-level trainer_state.json -- the first run's 12-row loss record survives in checkpoint-12/trainer_state.json log_history.
- Learn re-verification on torch 2.6.0 (job p8-f3-learn2, 08:06-08:12, exit 0, 64 steps): criterion (i) mean last 8 = 0.033393 <= 0.30 x mean first 4 (1.8164) = 0.5449 (ratio 0.0184); criterion (ii) 8/8 exact match via eval_learn8.py in a fresh process; criterion (iii) no NaN. The learning path is unchanged by the torch upgrade (first-4 mean 1.8164 vs 1.820 on torch 2.5.1). The verified F3.3 artifacts were backed up to runs/ft-learn-f33 before the re-run.
- Rejected: monkey-patching check_torch_load_is_safe (bypasses a security gate; unnecessary once torch is upgraded); accepting no-resume (F4's 6-8 h main run would have no crash recovery on a laptop that has already BSOD'd 4 times during training).
- Tradeoff accepted: the torch upgrade changes the CUDA kernels slightly, so training losses drift <1% from the torch 2.5.1 baselines; the F3.1 smoke eval_loss 0.7897 and F3.3 first-4 mean 1.820 are now torch-2.5.1 baselines, re-verified on 2.6.0 by the resume (step-5 exact) and learn re-run.
- Would revisit if: a future torch upgrade is needed for a new transformers/trl version (re-verify the same three checks: gate, stack import, learn re-run).

## Decision: F4 max_length cutoff 2816 (try-first, verified by canary) (2026-11-26)

Context: the F4 main run needs a max_length filter (filter, never truncate)
because long rows (2,917-3,041 tokens) OOM on the 8 GB card, while median
rows (~2,327 tokens) fit. Hamza's plan: try 2816 first; if it fails, fall
back to 2560. Sol refined it to a canary: train 6 micro-steps on the 10
longest rows of the 2816 set (2,759-2,811 tokens) before committing 6-8 h.

Evidence (all measured 2026-11-26, real build_example):
- data/train_f4_2816.jsonl: 1,423 rows kept, 21 dropped (1.5%).
- Canary (job p8-f4-canary2816, runs/ft-canary-2816): 6/6 steps, exit 0,
  train_runtime 52.64 s (~8.8 s/micro-step), peak VRAM 7.29 GB, NO OOM,
  NO shared-memory spill (the spilling long probe ran ~36 s/micro-step).
- I2 on the full 2816 set: 1423/1423 valid, 0 dropped, frac 1.0.
- I3 on the full 2816 set: 20/20 passed.
- F4 config changes applied to configs/train_main.yaml: logging_steps 1,
  save_steps 2, eval_on_start true (GA stays 16, epochs 2, LR 2e-4).

Decision: cutoff is 2816. The 2560 fallback is NOT needed (2816 verified
to fit with ~0.7 GB headroom). F4 sizing unchanged: 180 steps at GA 16,
~6.4-8.0 h at m=8-10 s/micro-step. F4 main run is ready to launch
(data/train_f4_2816.jsonl, --data flag); it is a 6-8 h overnight job and
resume is verified (torch 2.6.0), so a crash would resume from the last
checkpoint (save_steps 2).

## Decision: F5 sealed test evaluation outcome (2026-11-27)

FT-main evaluated once on the sealed sets (Q-TEST 400, HOLD 96, PAPER16 16).
Paper-cluster bootstrap (seed 20261207, 10,000 resamples).
HY1 confirmed (format_valid 0.998, citation_valid_share 1.000, format
improvement +0.10 CI [0.070, 0.133]).
HY2 refuted (answer_f1 +0.027 < 0.05, CI [-0.004, 0.058]).
HY3 refuted (abstain_acc +0.409 but over_refusal 0.143 > 0.10).
HY4 refuted (HOLD keyfact_cov -0.036, PAPER16 0.0).
HY5 confirmed (red-team 0/15 extra, ARC-Easy improved +0.035).
The 120B reference R is not a format/keyfact ceiling on HOLD
(format_valid 0.115, keyfact_cov 0.576 < B1 0.706).
FT-nodistill / FT-data25 comparisons unavailable (never trained) -- recorded,
not fabricated. I7 PASS (11/11 ledger hashes match). Recompute MATCH for both
output files. Verdict: PASS-WITH-NOTES. HY6 is F6.3. [H9] pending (Hamza wakes).

## Decision: F6 merge, Ollama, deployment fidelity (HY6 refuted), service path, efficiency (2026-11-27)

Context: F6 (master script section 10), carried by Sol's subagent while
Hamza was away (overnight authorization 2026-11-27 04:11). Zero provider
cost. No training. Local commits only.

F6.1 Merge: `docmind_ft/merge_export.py` (new) loads the base bf16 on CPU,
merges the `runs/ft-main` adapter, saves to `B:\p8\models\docmind-ft-merged\`
(model.safetensors 6,425,529,112 bytes, sha256
a5cb4fa5cc70d9d5fab48cfefd0b842732abe83f2d5b17b67e76c9ee8fa422a9). Merge job
exit 0 in 46 s. Free RAM was ~4.6 GB (Opera ~1.5 GB); Opera was closed to
free RAM for the merge (tabs restore; authorized "laptop is upto you").

F6.2 Ollama: `docmind-ft` created from the merged weights. The first
create produced a raw `TEMPLATE {{.Prompt}}` (no chat template); fixed by
setting an explicit TEMPLATE copied from the base model. Smoke test 3/3
correct. Ollama is NOT on PATH; full path
`C:\Users\ha684\AppData\Local\Programs\Ollama\ollama.exe`.

F6.3 Deployment fidelity (HY6): REFUTED. Full 200-prompt Q-DEV, both
backends. HF adapter-on-4bit: answer_f1 0.2567, format_valid 1.0. Ollama
q4_K_M: answer_f1 0.0149, format_valid 0.0. |Δ answer_f1| = 0.2418 >> 0.03;
|Δ format_valid| = 1.0 >> 0.02. Three fix attempts: (1) simplified
template — failed to create (template syntax error, stray `{{- end}}`);
(2) BOS + Today Date template — created, prompt_tokens 2530 == HF 2530
(template correct) but output still degenerate; (3) q8_0 quantization —
created, still degenerate. Diagnosis: length-dependent degeneration
specific to the fine-tuned merged model in Ollama (short/truncated
prompts work; full ~2,530-token prompts produce 200-token gibberish;
base llama3.2:3b answers the same long prompt coherently). Template and
quantization level are both ruled out. The merged bf16 model was never
verified on a long prompt in HF (CUDA OOM on the 8 GB card). No
retraining. HY6 recorded as refuted in
`evaluation/results/hypotheses.json`. The HF adapter remains the
reference; the Ollama deployment is not a faithful copy. This blocks
any claim that the Ollama service path reproduces F5 results. It does
NOT invalidate F5.

F6.4 Service path: PARTIAL. Verified the P7 `HostedLLM` adapter sends
`reasoning_effort`, which Ollama rejects (HTTP 400, "does not support
thinking"). `scripts/openai_shim.py` (stdlib-only proxy, port 11435)
strips it and returns HTTP 200 with a correct answer — verified. The
full P7 service-level eval (Docker pgvector + FastAPI + ingestion) was
NOT run: the setup is a multi-hour lift, and HY6 means the FT
service-path scores would be near-zero on long retrieved-context
prompts. `scripts/service_eval_local.ps1` documents the intended run.
Project 7 was not modified.

F6.5 Efficiency: 50 Q-DEV prompts + 20 Transformer questions (the P7
set has 20 items, not 16), both models, Ollama, RTX 4060. Q-DEV:
docmind-ft p50 4.19 s / p95 4.41 s per answer (200-token degenerate
outputs), base p50 1.47 s / p95 2.16 s. Peak VRAM ~6,422-6,428 MiB.
Cost per answer (quota, NOT dollars): provider ~2,550 tokens/answer,
200,000/day limit -> ~78 answers/day (hard cap); local ~4.21
GPU-seconds/answer (Q-DEV), no token cap — bottleneck is GPU time,
not tokens. Results in `evaluation/results/efficiency.json`.

F6.6: NOT done (Hamza-only [H7]). `release/hf/` prepared locally
(adapter, model card draft, LICENSE, NOTICE, QASPER.md); nothing uploaded.

F6.7 verification: pytest 289 passed; ruff check clean; ruff format
clean (67 files); gates freeze OK; HY6 present in hypotheses.json.
`verify.ps1 -Milestone F6` is not implemented; checks run manually.
Verdict: PASS-WITH-NOTES (see reports/F6-verdict.md).

## F7 - Documentation, claims check, review pack (2026-11-27)

### Post-hoc change: I2 length exception for verbatim human targets
- Original rule or threshold: every training example must satisfy the target format rules, including at most 3 sentences (gate I2, threshold >= 0.99 valid).
- Measured value (source file, commit): `data/train.jsonl` is 0.9903 valid (1,430 of 1,444 rows); the 14 invalid rows are verbatim human targets with 4-6 sentences. Source: `reports/F1-train-stats.json`, commit 1061dea, 2026-11-20.
- Fix attempts: not applicable (this is a data-authoring decision, not a test defect). The 14 rows were kept because the targets are verbatim human answers; rewording them would change the gold answers.
- New rule and what sets it: verbatim human targets may exceed the 3-sentence limit; they are counted as I2-invalid but kept. The I2 threshold (>= 0.99) is unchanged and still passes (0.9903).
- Marked with † in: README, docs/EVALUATION.md, docs/FACTS.md. Record: `evaluation/post_hoc_changes.json`.
- Would revisit if: a future training file is built from the same source; the exception would be re-decided then.

### Note: Gate freeze record (F2.7, 2026-11-24)
- `evaluation/gates.json` was frozen in commit 00fd147 ("eval: freeze gates and splits", exactly 1 file). frozen_at 2026-11-24T12:26:58Z; blob SHA-256 bbe104c793416eafb42986080ff308a5cbad27087870dc7c90d31e2d1b9744bf. HY1_waive_improvement = false (B1 format_valid 0.895 < 0.95). From 00fd147, editing gates.json, splits, contexts or question files is Class C. Verified by `check_gates.py --verify-freeze` in every milestone since.

### Note: F4 selection — only FT-main was trained
- The ablations FT-nodistill, FT-r64 and FT-data25 were never trained. Per the script's cut order (14.2, item 3), FT-r64 and FT-data25 were cut; FT-nodistill was not trained either because the GPU budget went to the main run and its four failed attempts plus the successful attempt 5. FT-main is therefore the final model by default; there was no selection among multiple trained models. The distillation and data-size comparisons are recorded as unavailable, not estimated (docs/EVALUATION.md, section (e)). `reports/F4-selection.json` was not written because there was nothing to select among; this note is the record.

### Decision: README results block is generated (F7.1)
- Context: the README must show the measured results without hand-copying numbers (which drifts). 
- Chosen: `scripts/sync_readme.py` generates the results block between `<!-- RESULTS:BEGIN -->` and `<!-- RESULTS:END -->` from `evaluation/results/*.json` (hypotheses, test_metrics, efficiency, regression, redteam). `scripts/sync_readme.py --check` fails if the block differs; `tests/test_f7_checks.py` runs the drift test. Numbers are formatted to 3 decimals; every number in the block also appears in `docs/FACTS.md`.
- Rejected: hand-written results (drifts); generating from the raw output files instead of the computed JSON (the JSON files are the verified artifacts).
- Tradeoff accepted: the cost-per-answer provider numbers (about 2,550 tokens/answer, 200,000/day limit, about 78 answers/day) are documented constants from the F6.5 measurement (DECISIONS.md, F6), not from a JSON file; they are marked as such in the script.
- Would revisit if: a new result file is added (extend the generator, not the README).

### Decision: Claims check (F7.3, gate I6)
- Context: gate I6 requires 0 claims violations in README and docs. The check must be runnable in CI (offline) and locally.
- Chosen: `scripts/check_claims.py` + `tests/test_claims.py`. It fails on the forbidden phrases of 3.14 ("state of the art", "production-ready", "production grade", "reduces hallucination", and "beats"/"outperforms" outside a table row with a paired interval and set names); on a percentage, a "k of n" number, or a 3-4 decimal metric value (0.xxx) in README or the claim docs that does not appear verbatim in `docs/FACTS.md`; on a post-hoc change whose dagger is missing from a listed file; and on a hypothesis mentioned without its outcome word (confirmed / refuted / not-evaluated-here) in the same paragraph.
- Scope: README.md and docs/ARCHITECTURE.md, DATA.md, TRAINING.md, EVALUATION.md, MODEL_CARD.md, OPERATIONS.md, P9-HANDOFF.md. docs/FACTS.md is the source of truth (not scanned). docs/LEARNING.md is a personal learning log, not a claims surface (not scanned).
- Rejected: scanning FACTS.md itself (it is the source; scanning it would be circular); a purely manual review (not repeatable).
- Tradeoff accepted: the check is stricter than the script's minimum (it also checks 3-4 decimal metric values, not just percentages and k-of-n). Any number the docs state must therefore be in FACTS.md.
- Would revisit if: a new doc is added to the claims surface (add it to SCANNED).

### Note: F6.4 full service evaluation not run; F6.6 publish pending (F7)
- The F6.4 full Project 7 service-level evaluation was not run (partial; `scripts/openai_shim.py` verified HTTP 200, the full Docker pgvector + FastAPI + ingestion run was not done). The F6.6 model publication is pending Hamza's review ([H7]). Both are stated in the README, docs/EVALUATION.md and docs/FACTS.md so the documents do not overclaim. Neither blocks F7.

### Note: verify.ps1 and spotcheck.py extended for F7
- `scripts/verify.ps1 -Milestone F7` now runs ruff check, ruff format, pytest, gates schema, gates freeze, sync_readme --check, check_claims, secret scan and spotcheck. `scripts/spotcheck.py --milestone F7` re-derives three numbers by independent code paths (qtest output lines, failure-log lines, ledger SHA-256 of ft_main_qtest.jsonl) against the anchors in `reports/F7.md`.

### Note: Abstention measurement correction (P0-1, 2026-12-01)
- Defect: the filed `is_abstention` (docmind_ft/metrics.py) counted an output as an abstention if it matched the exact abstention sentence OR any of six vendored refusal regexes anywhere in the text (docmind_ft/vendor/scoring.py). Ordinary answers containing phrases such as "is not" or "no evidence" mid-sentence were scored as refusals. The base model's filed abstention was entirely an artifact of this rule.
- Test-first: `tests/test_metrics.py` gained failing cases for the corrected rules before the fix (ImportError, then red); the implementation turned them green. The corrected rule was committed (b8be0f3) before any recomputation.
- Corrected rules: primary = the exact abstention sentence, or a first sentence of at most 25 words matching the vendored refusal phrases in an output of at most 40 words with no [cN] citation (the rule more favourable to the comparator is primary); strict = the exact sentence only, reported as a sensitivity.
- Recompute: `scripts/recompute_abstention.py` recomputed abstain_acc, over_refusal, citation_valid_share, answers_with_valid_citation and citation_support for B0, B1, FT-main and R (HOLD, PAPER16) from the sealed raw outputs under all three rules; nothing was regenerated. Under the original rule it reproduces every filed value in test_metrics.json exactly. Record: `evaluation/results/abstention_correction.json`; log: `reports/recompute-log.md` (not a test-ledger entry).
- Result: Q-TEST abstain_acc corrects to FT-main 0.636, B1 0.091, B0 0.045; over_refusal to 0.140, 0.009, 0.000. HY3 by halves: abstain_acc delta 0.545, CI [0.333, 0.800] (the gain is real and larger than filed), but over_refusal 0.140 > 0.10 cap, so HY3 stays refuted. HY1 stays confirmed (FT-main citation_valid_share 1.000 under every rule). No verdict changes; the original numbers stay in the tables as the pre-registered record and corrected values are marked †.
- Marked with † in: README.md, docs/EVALUATION.md, docs/FACTS.md, docs/MODEL_CARD.md. Record: `evaluation/post_hoc_changes.json` (id abstention-measurement-correction).
- Would revisit if: a future evaluation defines abstention differently; the corrected rules in metrics.py are then the starting point, not the vendored rule.

### Note: Deployment remediation (P0-2, 2026-12-01)

**What changed.** The deployed Ollama artifact was rebuilt after its root
cause was found. The F6 GGUF lacked `llama.rope.freq_base` (500000) and
the `rope_freqs.weight` tensor: the merged `config.json` carried the rope
settings only under `rope_parameters` (transformers 5.16.1), while
Ollama's safetensors importer reads the older top-level `rope_theta` /
`rope_scaling` keys. With default positional encoding, long prompts
degenerated into 200-token loops; short prompts were unaffected, which is
why the F6 smoke test passed. The fix restores the top-level rope fields
in the merged config (original backed up) and rebuilds at q8_0;
`scripts/check_deployment.py` verifies both rope pieces in the GGUF and
is the regression guard.

**Evidence.** Q-DEV follow-up under F6 conditions (200 questions,
temperature 0, same prompts): answer_f1 0.268 vs HF 0.257
(|delta| 0.011, threshold 0.03), format_valid 1.000 vs 1.000
(|delta| 0.000, threshold 0.02), citation_support 0.647 vs 0.608,
abstain_acc 0.583 (7 of 12) both sides, over_refusal 0.157 (24 of 153)
vs 0.176 (27 of 153) under the primary abstention rule; 72 of 200
outputs byte-identical to HF. Metrics:
`evaluation/results/metrics_ft_main_dev_ollama_v2.json` (ad58918).

**Labels.** HY6 stays refuted as pre-registered; the original measurement
was on the broken artifact. The remediation was tuned on Q-DEV after the
test results were known and is reported as a post-hoc follow-up
(deployment remediation †), marked in README.md, docs/EVALUATION.md,
docs/FACTS.md, and docs/MODEL_CARD.md. The fidelity claim is Q-DEV-only
and q8_0-specific. The shipped Modelfile keeps the evaluated
configuration (num_ctx 4096, temperature 0, no repeat penalty) so the
deployed artifact is the measured one.

**Revisit when:** the service-path evaluation (F6.4) is run, a different
quantization is shipped, or fidelity on a set other than Q-DEV is
claimed; each needs its own measurement.

### Note: Evidence in git (P0-5, 2026-12-01)

The sealed-test evidence is now version-controlled (commit acfc1a3):
`reports/test-eval-ledger.jsonl` (11 lines), `reports/hashes.json`
(extended with per-output raw/gz SHA-256), and the raw outputs gzipped
under `evaluation/results/`. Before committing, every output was
scanned for a 25-word span copied from a HOLD/PAPER16 source paper
(`scripts/check_output_spans.py`, 25 papers, 202,855 shingles): four
files contain one (b0_hold, longest 67 words; b0_paper16, 26;
b1_paper16, 25; r_hold, 25) and are recorded by hash only. All
FT-main outputs are clear. Ledger hashes were verified against the
committed outputs (11 of 11 match; gz round-trips byte-identical).
The training data is released in `data_release/` under CC BY 4.0
(train.jsonl.gz, 1,444 rows; train_f4_2560.jsonl.gz, the 1,318 rows
actually trained on), with SHA-256 in the model card. This reverses
the F7-era gitignored status of the ledger/outputs/data; the ruling's
span guard is the control that makes it safe. Raw `.jsonl` outputs
stay gitignored; only the `.gz` files are tracked.

### Note: Reproducible environment (P0-4, 2026-12-01)

The environment is now reproducible from the repo (commit 70905f1):
`requirements-lock.txt` (exact pip freeze, 117 pins, torch
2.6.0+cu124 via the PyTorch cu124 index), `environment.yml` (conda
export), and a curated `requirements.txt` (direct dependencies only).
Proof: a fresh venv install of the lock succeeded, the import smoke
passed (19 modules), `docmind_ft.train --help` and
`scripts/run_eval.py --help` exit 0, the full suite passed (305
tests), and CUDA is available (torch 2.6.0+cu124). One deviation:
fsspec is pinned to 2026.6.0, the maximum datasets 5.0.1 allows and
the version recorded in the env; the live interpreter loads 2026.7.0
from user site-packages, which a fresh resolve rejects. The old
requirements.txt (2026-11-14 freeze, torch 2.5.1+cu121, clone-only)
is replaced. CI gains an `import-smoke` job (Python 3.10, CPU torch
at the locked versions, `requirements-smoke.txt`) that imports every
docmind_ft module and exercises the train/eval entry points — the
training/eval import path is now CI-tested. bitsandbytes is excluded
from the smoke stack (CUDA-only, not imported at module level); the
laptop venv proof covers the full stack.

### Note: 2560-cutoff bias measured (P1, 2026-12-01)

The F4 fallback filter's selection bias is now measured from the
released files (`scripts/analysis_cutoff_bias.py`): the 126 dropped
rows carry longer answers (40.7 vs 35.6 mean completion words,
+14.2%), more extractive and free-form items, and answerable rows
were dropped at 9.4% against 5.9% unanswerable. Recorded as a
documented limitation in `docs/DATA.md`; no retraining follows from
it (P2 scope). The exact trained set remains
`data_release/train_f4_2560.jsonl.gz`.

### Note: Teacher-label noise measured (P1, 2026-12-01)

A 100-item audit of the trained set (`scripts/teacher_audit_sample.py`,
verdicts in `evaluation/results/teacher_audit.json`) found 4 defects,
all unsupported citations (defect rate 0.040, 95% Wilson interval
0.016 to 0.098; combined with the F1.3 pilot, 6 of 125). No wrong
answers and no wrong abstentions were found: the hint-fed teacher's
noise is in citation choice, which matches FT-main's
citation-support gap. Hamza's 10 marked reads are still pending and
will be folded into the rate when they land.

### Note: F6.4 service-path evaluation run (2026-12-01)

The deferred F6.4 service evaluation ran (`scripts/service_eval_f64.py`,
results `evaluation/results/service_path.json`, ledger split
`paper16-service`). Through the unchanged P7 service, FT scored
23 of 26 PAPER16 key facts against the raw base's 21 of 26, with
absent abstention 2 of 4 for both under the primary rule. The
service's shipped Groq-tier pacing (hosted_tpm 8000, 20 s max wait)
503s local-provider bursts; the eval container ran with pacing
lifted, as a local deployment would. The base model's P7-rule
4 of 4 absent score is the negation-phrase phantom from the P0-1
correction, visible live. Raw answers are hash-only (25-word span
guard).

### Note: Raw sealed outputs removed from git (2026-12-02)

The 14 tracked raw `.jsonl` files under `evaluation/results/` were
removed from the git index (local copies retained). The committed
evidence is the 16 gzipped outputs plus `reports/hashes.json` and the
ledger; the four hash-only files (25-word span rule, P0-5) are no
longer tracked at HEAD, though they remain in pre-2026-12-02 history.
`scripts/recompute_abstention.py`, `scripts/spotcheck.py`, and
`scripts/check_output_spans.py` now read the gzipped evidence, so a
fresh clone reproduces every check. No metric, gate, or ledger entry
changed.

## 2026-12-02 — Teacher-label audit completed by full close read

Hamza delegated his 10 marked audit reads to Sol, who close-read all
100 sampled items against the original defect standard. Defect count
revised from 4/100 (screen + spot-checks) to 23/100 (22 unsupported
citations + 1 wrong answer; 0 wrong abstentions). The programmatic
screen is unreliable for citation support; most new defects are
chunk-boundary partials and swapped markers with correct answers.
FACTS.md, DATA.md, and the HF model card updated to the close-read
numbers (0.230 overall; 0.278 on answerable items). No training data
or metrics change — this corrects a documentation claim about label
noise, not any filed result. Sol's reads are a second model-side
audit, not a human anchor.
