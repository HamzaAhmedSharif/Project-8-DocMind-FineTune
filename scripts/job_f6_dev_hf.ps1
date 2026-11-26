# F6.3 step 1: Q-DEV (200) with FT-main adapter on 4-bit base (hf backend).
$ErrorActionPreference = "Stop"
cd "A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune"
$env:HF_HOME = "B:\p8\hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"
$py = "B:\Applications\MiniConda\envs\docmind-ft\python.exe"
& $py scripts\run_eval.py --model FT-main --split dev --backend hf --model-id meta-llama/Llama-3.2-3B-Instruct --revision 0cb88a4f764b7a12671c53f0838cd831a0843b95 --adapter runs\ft-main --prompt-file evaluation\baselines\b1_frozen.txt --out evaluation\results\ft_main_dev.jsonl
exit $LASTEXITCODE
