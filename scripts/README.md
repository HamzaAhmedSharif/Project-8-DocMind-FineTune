# Scripts

## Core pipeline

| Script | Role |
|---|---|
| `fetch_qasper.py`, `fetch_heldout.py` | Download QASPER and the held-out papers |
| `build_contexts.py` | Freeze retrieval contexts per split (hashes in `evaluation/gates.json`) |
| `build_train.py`, `build_dev_loss.py`, `build_learn8.py`, `build_probe_sets.py` | Build training / dev-loss / probe data |
| `run_teacher_pilot.py`, `run_teacher_full.py` | Local teacher (qwen3:8b) target generation |
| `calibrate_p0.py` | Abstention base-rate calibration |
| `smoke_qlora.py`, `eval_learn8.py` | Training smoke and learning test |
| `run_eval.py` | Generate outputs for one (model, split) |
| `compute_metrics.py` | Score one split's outputs |
| `final_eval_compute.py` | Full sealed-test metrics + hypothesis verdicts |
| `recompute_abstention.py` | Post-hoc abstention rescoring from sealed outputs |
| `error_analysis.py`, `run_redteam.py` | Failure taxonomy; red-team cases |
| `service_eval_f64.py` | F6.4 service-path evaluation through the P7 service |
| `analysis_cutoff_bias.py`, `teacher_audit_sample.py` | P1 measurements |
| `make_results_figure.py` | Regenerate `docs/assets/results.svg` |
| `sync_readme.py` | Regenerate the README results block (`--check` verifies) |
| `openai_shim.py` | Localhost proxy stripping params Ollama rejects |

## Checks (all run in CI)

| Script | Gate |
|---|---|
| `check_gates.py --verify-freeze` | Frozen gates/splits/contexts unchanged since F2.7 |
| `check_vendor.py --offline` | Vendored P7 files byte-exact vs provenance |
| `check_claims.py` | Every number in docs traces to `docs/FACTS.md`; no banned claims |
| `check_leakage.py`, `check_mask.py` | Train/test leakage; completion masking |
| `check_deployment.py` | Ollama GGUF carries Llama 3 RoPE metadata |
| `check_output_spans.py` | No committed output contains a 25-word verbatim paper span |
| `import_smoke.py` | Every `docmind_ft` module imports in the CI smoke env |
| `spotcheck.py --milestone F7` | Independent recomputation of headline anchors |

## Historical execution records

`job_*.ps1`, `f5_compute_all.ps1`, `final_eval.ps1`, and
`service_eval_local.ps1` are the exact wrappers that produced the
recorded runs (via `run_detached.ps1`). They are kept as execution
records and are not maintained as general-purpose entry points;
`verify.ps1` and `check.ps1` are the supported local check runners.
