# P0-2 HY6 follow-up: Q-DEV eval of docmind-ft-v2 (fixed GGUF) via Ollama.
cd "A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune"
$env:HF_HOME = "B:\p8\hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\run_eval.py --model FT-main --split dev --backend ollama --model-id docmind-ft-v2 --prompt-file evaluation\baselines\b1_frozen.txt --out evaluation\results\ft_main_dev_ollama_v2.jsonl
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
B:\Applications\MiniConda\envs\docmind-ft\python.exe scripts\compute_metrics.py --split dev --outputs evaluation\results\ft_main_dev_ollama_v2.jsonl --out evaluation\results\metrics_ft_main_dev_ollama_v2.json
exit $LASTEXITCODE
