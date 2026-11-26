# F6.3 step 2: Q-DEV (200) through the Ollama backend (docmind-ft, q4_K_M).
$ErrorActionPreference = "Stop"
cd "A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune"
$env:HF_HOME = "B:\p8\hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"
$py = "B:\Applications\MiniConda\envs\docmind-ft\python.exe"
& $py scripts\run_eval.py --model FT-main-ollama --split dev --backend ollama --model-id docmind-ft --prompt-file evaluation\baselines\b1_frozen.txt --out evaluation\results\ft_main_dev_ollama.jsonl
exit $LASTEXITCODE
