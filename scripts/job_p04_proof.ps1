$ErrorActionPreference = "Continue"
cd "A:\HDD\Work\VS Code - Python\GitHub\Project-8-DocMind-FineTune"
$verdict = "B:\p8\venv-proof-verdict.txt"
$env:HF_HOME = "B:\p8\hf-cache"
$py = "B:\Applications\MiniConda\envs\docmind-ft\python.exe"
$vpy = "B:\p8\venv-proof\Scripts\python.exe"

Write-Host "=== step 1: create venv ==="
if (-not (Test-Path $vpy)) {
    & $py -m venv B:\p8\venv-proof
    Write-Host "venv create exit: $LASTEXITCODE"
} else {
    Write-Host "venv exists, reusing"
}

Write-Host "=== step 2: pip install lock ==="
& $vpy -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple/
Write-Host "pip upgrade exit: $LASTEXITCODE"
& $vpy -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ --find-links https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu124/ -r requirements-lock.txt
$installExit = $LASTEXITCODE
Write-Host "install exit: $installExit"
if ($installExit -ne 0) {
    "PROOF_FAIL install exit=$installExit" | Out-File -Encoding ascii $verdict
    exit $installExit
}

Write-Host "=== step 3: import smoke ==="
& $vpy scripts\import_smoke.py
$smokeExit = $LASTEXITCODE
Write-Host "smoke exit: $smokeExit"

Write-Host "=== step 4: entry-point --help ==="
& $vpy -m docmind_ft.train --help > B:\p8\train-help.txt 2>&1
$trainExit = $LASTEXITCODE
Write-Host "train --help exit: $trainExit"
Get-Content B:\p8\train-help.txt | Select-Object -First 3
& $vpy scripts\run_eval.py --help > B:\p8\eval-help.txt 2>&1
$evalExit = $LASTEXITCODE
Get-Content B:\p8\eval-help.txt | Select-Object -First 3
Write-Host "run_eval --help exit: $evalExit"

Write-Host "=== step 5: pytest ==="
& $vpy -m pytest -q --basetemp=B:\p8\pytest-tmp-p04venv
$pytestExit = $LASTEXITCODE
Write-Host "pytest exit: $pytestExit"

Write-Host "=== step 6: cuda check ==="
& $vpy -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
$cudaExit = $LASTEXITCODE

if (($smokeExit -eq 0) -and ($trainExit -eq 0) -and ($evalExit -eq 0) -and ($pytestExit -eq 0) -and ($cudaExit -eq 0)) {
    "PROOF_OK install=0 smoke=0 train_help=0 eval_help=0 pytest=0" | Out-File -Encoding ascii $verdict
    Write-Host "PROOF_OK"
    exit 0
} else {
    "PROOF_FAIL smoke=$smokeExit train_help=$trainExit eval_help=$evalExit pytest=$pytestExit cuda=$cudaExit" | Out-File -Encoding ascii $verdict
    Write-Host "PROOF_FAIL"
    exit 1
}
