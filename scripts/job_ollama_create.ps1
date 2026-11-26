# F6.2: create the docmind-ft model in Ollama from the merged bf16 weights.
$ErrorActionPreference = "Stop"
cd "A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune"
$ollama = "C:\Users\ha684\AppData\Local\Programs\Ollama\ollama.exe"
& $ollama create docmind-ft -f deploy\ollama\Modelfile --quantize q4_K_M
exit $LASTEXITCODE
