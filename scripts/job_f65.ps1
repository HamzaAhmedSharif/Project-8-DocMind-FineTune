# F6.5: efficiency measurement (Ollama docmind-ft q8_0 vs llama3.2:3b).
$ErrorActionPreference = "Stop"
cd "A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune"
$env:HF_HOME = "B:\p8\hf-cache"
$env:HF_HUB_OFFLINE = "1"
B:\Applications\MiniConda\envs\docmind-ft\python.exe reports\logs\f65_efficiency.py
exit $LASTEXITCODE
