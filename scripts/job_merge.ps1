# F6.1: merge the F4 adapter into the base model (bf16, CPU) and export.
# Long job — run via run_detached.
$ErrorActionPreference = "Stop"
cd "A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune"
$env:HF_HOME = "B:\p8\hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"
B:\Applications\MiniConda\envs\docmind-ft\python.exe -m docmind_ft.merge_export --adapter runs\ft-main --out B:\p8\models\docmind-ft-merged
exit $LASTEXITCODE
