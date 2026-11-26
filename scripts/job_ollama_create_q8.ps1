# F6.3 attempt 3: re-create docmind-ft with q8_0 quantization (higher fidelity).
# Rationale: q4_K_M degrades the fine-tuned model's long-context behavior;
# base llama3.2:3b works on the same long prompt, so the issue is specific to
# the q4_K_M quantization of the merged FT weights. Template is already correct
# (Modelfile4: BOS + Today Date, prompt_tokens 2530 == HF).
$ErrorActionPreference = "Stop"
cd "A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune"
$ollama = "C:\Users\ha684\AppData\Local\Programs\Ollama\ollama.exe"
& $ollama create docmind-ft -f deploy\ollama\Modelfile --quantize q8_0
exit $LASTEXITCODE
