# F6.4: run the unchanged Project 7 service locally against Ollama.
# READ-ONLY wrt Project 7: this script never writes into the P7 checkout.
# It starts the local pgvector container, the openai_shim (which strips the
# P7 adapter's `reasoning_effort` parameter that Ollama rejects), and the
# P7 FastAPI service from its own environment, then runs the service-level
# evaluation on the 16 Transformer-paper questions for (i) docmind-ft and
# (ii) llama3.2:3b through the same path.
#
# Prerequisites (one-time, Hamza):
#   - Docker Desktop running; the pgvector image pgvector/pgvector:pg17.
#   - The P7 service environment `docmind-service` (conda) installed.
#   - The Transformer paper ingested into the local pgvector DB
#     (P7 scripts/ingest_corpus.py; see P7 docs/OPERATIONS.md).
#   - Ollama running with models docmind-ft and llama3.2:3b.
#
# Environment used by the service (Ollama via the shim):
#   DOCMIND_LLM_PROVIDER=hosted
#   DOCMIND_LLM_BASE_URL=http://127.0.0.1:11435/v1   (the shim, NOT Ollama directly)
#   DOCMIND_LLM_MODEL=docmind-ft                     (or llama3.2:3b for run ii)
#   DOCMIND_LLM_API_KEY=ollama                      (dummy placeholder, not a secret)
#   Request and token limits high; default guardrails and evidence gate on;
#   cache off; shipped retrieval config.
#
# Status (2026-11-27): the adapter-compat check and the shim are VERIFIED
# (reasoning_effort -> HTTP 400 from Ollama; through the shim -> HTTP 200).
# The full service run below is DOCUMENTED but was NOT executed in F6:
# the FT model's length-dependent degeneration (HY6 refuted) means the
# service path (long retrieved-context prompts) would score near-zero for
# docmind-ft, and the Docker/service/ingestion setup is a multi-hour lift.
# Run this script only after HY6 is fixed or when a baseline service-path
# measurement is explicitly wanted. Results go to
# evaluation/results/service_path.json (ledger split name PAPER16-service).
$ErrorActionPreference = "Stop"
$P8 = "A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune"
$P7 = "A:\HDD\Work\VS Code - Python\GitHub\Project-7-DocMind-Service"

# 1. pgvector (local dev DB, same settings as P7 M3.0).
docker compose -f "$P7\deploy\compose.dev.yml" up -d db

# 2. openai_shim on port 11435 (strips reasoning_effort for Ollama).
$shim = Get-Process -Name python -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -like "*docmind-ft*" -and (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine -like "*openai_shim*"
}
if (-not $shim) {
    Start-Process -FilePath "B:\Applications\MiniConda\envs\docmind-ft\python.exe" -ArgumentList "$P8\scripts\openai_shim.py --port 11435" -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

# 3. P7 service (local, from its own environment; NOT Docker).
#    Served on 127.0.0.1:8010. Uses the shim as its LLM base URL.
$env:DOCMIND_LLM_PROVIDER = "hosted"
$env:DOCMIND_LLM_BASE_URL = "http://127.0.0.1:11435/v1"
$env:DOCMIND_LLM_API_KEY = "ollama"
$env:DOCMIND_DATABASE_URL = "postgresql://postgres@127.0.0.1:5433/docmind"
$env:DOCMIND_DATABASE_URL_DIRECT = $env:DOCMIND_DATABASE_URL
# Model is set per run below (docmind-ft, then llama3.2:3b).
Write-Output "Service env configured. Start the P7 service with:"
Write-Output "  cd $P7; conda activate docmind-service; uvicorn docmind_service.main:app --host 127.0.0.1 --port 8010"
Write-Output "Then run P7 evaluation/run_service_eval.py adapted to DOCMIND_LLM_MODEL"
Write-Output "for docmind-ft and llama3.2:3b, and save evaluation/results/service_path.json."
Write-Output "F6.4 full service run NOT executed in F6 (see header). Exiting without running the service."
exit 0
